"""Post hoc, single-pass test-split evaluation of the 30 reset-switched A1/A2 checkpoints at T=16.

Design (fixed before any test read, saved in evidence/reset_switch_test/protocol.json):
- the same 30 validation-selected checkpoints as the validation reset intervention (scripts/reset/run_reset_intervention.py);
- A1: enable exact detached soft reset at all seven layers; A2: disable it; all parameters/buffers unchanged;
- one pass over each dataset's locked test split (frames built on the fly; no cache writes), no selection,
  no retraining; the unswitched networks must reproduce the stored test predictions exactly (replay gate).
GPU sharing with training is acceptable: this is not a timing measurement.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import environment_summary, file_sha256, stable_hash, utc_now  # noqa: E402
from experiments.data import DATASET_META, build_dataset  # noqa: E402
from experiments.engine import confusion_metrics, make_loader, seed_everything  # noqa: E402
from scripts.main_study.measure_gpu_energy import config_for  # noqa: E402
from scripts.reset.run_reset_intervention import set_reset, state_hash, synthetic_checks  # noqa: E402,F401
from scripts.common.stats_lib import clean_record, per_sample  # noqa: E402

OUT = EVIDENCE / "reset_switch_test"
DATASETS = ["cifar10_dvs", "dvs_gesture", "hardvs"]
MODELS = ["lpsn_a1_lif_init", "lpsn_a2_soft"]


def save(name: str, value) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        raise RuntimeError("single-pass design: protocol.json exists; refusing a second test pass")
    torch.set_num_threads(8)
    configs, sources = {}, []
    for dataset in DATASETS:
        for seed in SEEDS:
            for model in MODELS:
                cfg, path = config_for(dataset, model, seed, t=16)
                cfg = replace(cfg, cache_frames=False, num_workers=8, device="cuda:0")
                ckpt = cfg.run_dir / "checkpoint_best.pt"
                stored = clean_record(cfg.run_dir)
                sources.append({"dataset": dataset, "seed": seed, "trained_model": model, "config_path": str(path),
                                "config_sha256": file_sha256(path), "checkpoint_path": str(ckpt),
                                "checkpoint_sha256": file_sha256(ckpt), "batch_size": cfg.batch_size,
                                "stored_test_accuracy": stored["accuracy"], "stored_test_macro_f1": stored["macro_f1"]})
                configs[dataset, seed, model] = cfg
    protocol = {
        "created_at_before_test_reads": utc_now(), "script_sha256": file_sha256(Path(__file__)),
        "environment": environment_summary(), "gpu_snapshot": subprocess.check_output(["nvidia-smi"], text=True),
        "status": "post hoc diagnostic specified after the validation intervention results were known",
        "datasets": DATASETS, "seeds": SEEDS, "trained_models": MODELS, "T": 16, "split": "test (locked)",
        "passes": 1, "frames": "built on the fly from raw events; no cache written",
        "intervention": "A1: enable exact detached soft reset (beta=V_th) at all seven LP-SN layers; A2: disable reset; parameters and normalization buffers unchanged; eval mode",
        "replay_gate": "unswitched predictions must equal the stored clean per-sample test predictions for every example",
        "estimand": "test-split effect of the inference-time reset switch conditional on fitted weights; and, for HARDVS, A2-trained weights without reset versus A1-trained weights (identical no-reset dynamics)",
        "selection": "none (no checkpoint, threshold or model selection uses these outputs)",
        "limits": "not an effect of training with reset; not a confirmatory test; descriptive per-seed results",
        "sources": sources,
    }
    save("protocol.json", protocol)
    shutil.copy2(__file__, OUT / "executed_source.py")
    records = []
    started = time.perf_counter()
    for dataset in DATASETS:
        cfg0 = configs[dataset, SEEDS[0], MODELS[0]]
        ds, split = build_dataset(cfg0, "test")
        ids = [r["id"] for r in ds.records]
        labels = np.array([int(r["label"]) for r in ds.records])
        nets = {}
        for seed in SEEDS:
            for model_name in MODELS:
                cfg = configs[dataset, seed, model_name]
                seed_everything(seed)
                base, _, ckpt_path = _load_checkpoint(cfg)
                base.eval()
                switched = copy.deepcopy(base).eval()
                assert set_reset(switched, model_name == MODELS[0]) == 7
                nets[seed, model_name] = (base, switched, [state_hash(base), state_hash(switched)], ckpt_path)
        preds = {k: ([], []) for k in nets}
        seen = []
        input_hash = hashlib.sha256()
        with torch.inference_mode():
            for frames, batch_labels, batch_ids, _stats in make_loader(ds, cfg0, shuffle=False):
                input_hash.update(frames.contiguous().numpy().tobytes())
                x = frames.to("cuda:0")
                seen.extend(batch_ids)
                for key, (base, switched, _, _) in nets.items():
                    for index, net in enumerate((base, switched)):
                        out = net(x)
                        preds[key][index].extend(out.mean(0).argmax(-1).cpu().tolist())
                        functional.reset_net(net)
                if len(seen) % 4000 < cfg0.batch_size:
                    print(json.dumps({"dataset": dataset, "samples": len(seen), "seconds": round(time.perf_counter() - started)}), flush=True)
        assert seen == ids
        k = int(DATASET_META[dataset]["classes"])
        for (seed, model_name), (base, switched, before, ckpt_path) in nets.items():
            after = [state_hash(base), state_hash(switched)]
            stored_rows = per_sample(configs[dataset, seed, model_name].run_dir, clean_record(configs[dataset, seed, model_name].run_dir))
            stored = {r["sample_id"]: int(r["prediction"]) for r in stored_rows}
            replay_agreement = float(np.mean([stored[i] == p for i, p in zip(ids, preds[seed, model_name][0])]))
            metrics = []
            for p in preds[seed, model_name]:
                cm = np.zeros((k, k), dtype=np.int64)
                np.add.at(cm, (labels, np.array(p)), 1)
                metrics.append(confusion_metrics(cm))
            name = f"predictions_{dataset}_{model_name}_seed{seed}.jsonl"
            with (OUT / name).open("w") as handle:
                for i, sid in enumerate(ids):
                    handle.write(json.dumps({"sample_id": sid, "label": int(labels[i]),
                                             "baseline_prediction": preds[seed, model_name][0][i],
                                             "switched_prediction": preds[seed, model_name][1][i]}) + "\n")
            records.append({"dataset": dataset, "trained_model": model_name, "seed": seed, "samples": len(ids),
                            "baseline_reset": model_name == MODELS[1], "switched_reset": model_name == MODELS[0],
                            "baseline": metrics[0], "switched": metrics[1],
                            "delta_accuracy": metrics[1]["accuracy"] - metrics[0]["accuracy"],
                            "delta_macro_f1": metrics[1]["macro_f1"] - metrics[0]["macro_f1"],
                            "prediction_changed_fraction": float(np.mean(np.array(preds[seed, model_name][0]) != np.array(preds[seed, model_name][1]))),
                            "replay_agreement_with_stored_test_predictions": replay_agreement,
                            "states_unchanged": before == after, "checkpoint_sha256": file_sha256(ckpt_path),
                            "input_tensor_sha256": input_hash.hexdigest(), "predictions_file": name})
            save("per_checkpoint.json", {"records": records})
        if any(r["replay_agreement_with_stored_test_predictions"] < 1.0 for r in records if r["dataset"] == dataset):
            save("completion.json", {"aborted": True, "reason": f"replay gate failed on {dataset}", "at": utc_now()})
            raise SystemExit(f"replay gate failed on {dataset}")
        del nets
        torch.cuda.empty_cache()
    summary = {}
    for dataset in DATASETS:
        for model_name in MODELS:
            sel = [r for r in records if r["dataset"] == dataset and r["trained_model"] == model_name]
            summary[f"{dataset}/{model_name}"] = {
                "baseline_accuracy": 100 * float(np.mean([r["baseline"]["accuracy"] for r in sel])),
                "switched_accuracy": 100 * float(np.mean([r["switched"]["accuracy"] for r in sel])),
                "baseline_macro_f1": 100 * float(np.mean([r["baseline"]["macro_f1"] for r in sel])),
                "switched_macro_f1": 100 * float(np.mean([r["switched"]["macro_f1"] for r in sel])),
                "delta_macro_f1": 100 * float(np.mean([r["delta_macro_f1"] for r in sel])),
                "delta_accuracy": 100 * float(np.mean([r["delta_accuracy"] for r in sel])),
                "seeds_macro_f1_up": sum(1 for r in sel if r["delta_macro_f1"] > 0),
                "replay_agreement_min": min(r["replay_agreement_with_stored_test_predictions"] for r in sel)}
    save("completion.json", {"completed_at": utc_now(), "checkpoint_pairs": len(records), "summary": summary,
                             "total_seconds": time.perf_counter() - started})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
