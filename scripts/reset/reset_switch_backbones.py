"""Inference-time reset switch for the A1/A2 checkpoints of all three backbones at T=32 (post hoc diagnostic).

Usage: reset_switch_backbones.py --phase validation    (first)
       reset_switch_backbones.py --phase test          (one pass, only after the validation phase completed)

Design (written to <phase>/protocol.json before any read of that split; each phase runs once):
- 60 validation-selected checkpoints: A1 and A2, five seeds, CIFAR10-DVS and DVS-Gesture, VGG-Small, half-width VGG,
  and spiking ResNet-18, all at T=32;
- A1: enable exact detached soft reset in every LP-SN layer; A2: disable it; parameters and normalization buffers
  unchanged; evaluation mode; frames built on the fly, no cache writes;
- replay gate: unswitched networks must reproduce the stored best validation macro-F1 (validation phase) or the stored
  per-sample test predictions (test phase) exactly.
Estimand: for each backbone, the training-rule x inference-rule comparison used for HARDVS (A2-trained weights without
reset run exactly A1's dynamics). Descriptive; not an effect of training with reset.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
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
from scripts.common.paths import ARCHITECTURE_RUNS, EVIDENCE, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import environment_summary, file_sha256, load_config, utc_now  # noqa: E402
from experiments.data import DATASET_META, build_dataset  # noqa: E402
from experiments.engine import confusion_metrics, make_loader, seed_everything  # noqa: E402
from scripts.main_study.measure_gpu_energy import config_for  # noqa: E402
from scripts.reset.run_reset_intervention import set_reset, state_hash  # noqa: E402
from scripts.common.stats_lib import clean_record, per_sample  # noqa: E402

OUT = EVIDENCE / "reset_switch_backbones"
DATASETS = ["cifar10_dvs", "dvs_gesture"]
BACKBONES = {"vgg_small": 7, "vgg_small_half": 7, "spiking_resnet18": 18}   # LP-SN layers per network
MODELS = ["lpsn_a1_lif_init", "lpsn_a2_soft"]


def config_of(dataset: str, backbone: str, model: str, seed: int):
    if backbone == "vgg_small":
        cfg, path = config_for(dataset, model, seed, t=32)
    else:
        path = (ARCHITECTURE_RUNS / dataset / backbone / model / "T32" / f"seed_{seed}" / "config.yml")
        cfg = load_config(path)
    return replace(cfg, cache_frames=False, num_workers=8, device="cuda:0"), path


def save(folder: Path, name: str, value) -> None:
    (folder / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run(phase: str) -> None:
    folder = OUT / phase
    split = "val" if phase == "validation" else "test"
    if phase == "test" and not (OUT / "validation" / "completion.json").exists():
        raise SystemExit("run the validation phase first")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "protocol.json").exists():
        raise RuntimeError(f"single-pass design: {phase}/protocol.json exists; refusing a second pass")
    torch.set_num_threads(8)
    configs, sources = {}, []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in SEEDS:
                for model in MODELS:
                    cfg, path = config_of(dataset, backbone, model, seed)
                    ckpt = cfg.run_dir / "checkpoint_best.pt"
                    train_result = json.loads((cfg.run_dir / "train_result.json").read_text())
                    sources.append({"dataset": dataset, "backbone": backbone, "seed": seed, "trained_model": model,
                                    "config_path": str(path), "config_sha256": file_sha256(path),
                                    "checkpoint_path": str(ckpt), "checkpoint_sha256": file_sha256(ckpt),
                                    "stored_best_validation_macro_f1": train_result["best_validation_value"]})
                    configs[dataset, backbone, seed, model] = cfg
    protocol = {
        "created_before_reads_of_split": split, "created_at": utc_now(), "script_sha256": file_sha256(Path(__file__)),
        "environment": environment_summary(), "gpu_snapshot": subprocess.check_output(["nvidia-smi"], text=True),
        "status": "post hoc diagnostic specified after the architecture results were known",
        "phase": phase, "split": split, "datasets": DATASETS, "backbones": list(BACKBONES), "seeds": SEEDS,
        "trained_models": MODELS, "T": 32, "passes": 1, "frames": "built on the fly from raw events; no cache written",
        "intervention": "A1: enable exact detached soft reset (beta=V_th) in every LP-SN layer; A2: disable reset; parameters and normalization buffers unchanged; eval mode",
        "replay_gate": ("unswitched validation macro-F1 equals the stored best validation macro-F1" if phase == "validation"
                        else "unswitched predictions equal the stored clean per-sample test predictions for every example"),
        "selection": "none (no checkpoint, threshold or model selection uses these outputs)",
        "limits": "fitted weights and normalization fixed; not an effect of training with reset; descriptive per-seed results",
        "sources": sources,
    }
    save(folder, "protocol.json", protocol)
    shutil.copy2(__file__, folder / "executed_source.py")
    records, started = [], time.perf_counter()
    for dataset in DATASETS:
        cfg0 = configs[dataset, "vgg_small", SEEDS[0], MODELS[0]]
        ds, _ = build_dataset(cfg0, split)
        ids = [r["id"] for r in ds.records]
        labels = np.array([int(r["label"]) for r in ds.records])
        nets = {}
        for key, cfg in configs.items():
            if key[0] != dataset:
                continue
            seed_everything(key[2])
            base, _, ckpt_path = _load_checkpoint(cfg)
            base.eval()
            switched = copy.deepcopy(base).eval()
            assert set_reset(switched, key[3] == MODELS[0]) == BACKBONES[key[1]], key
            nets[key] = (base, switched, [state_hash(base), state_hash(switched)], ckpt_path)
        preds = {k: ([], []) for k in nets}
        seen, input_hash = [], hashlib.sha256()
        with torch.inference_mode():
            for frames, _batch_labels, batch_ids, _stats in make_loader(ds, cfg0, shuffle=False):
                input_hash.update(frames.contiguous().numpy().tobytes())
                x = frames.to("cuda:0")
                seen.extend(batch_ids)
                for key, (base, switched, _, _) in nets.items():
                    for index, net in enumerate((base, switched)):
                        preds[key][index].extend(net(x).mean(0).argmax(-1).cpu().tolist())
                        functional.reset_net(net)
        assert seen == ids
        k = int(DATASET_META[dataset]["classes"])
        for key, (base, switched, before, ckpt_path) in nets.items():
            _, backbone, seed, model = key
            metrics = []
            for p in preds[key]:
                cm = np.zeros((k, k), dtype=np.int64)
                np.add.at(cm, (labels, np.array(p)), 1)
                metrics.append(confusion_metrics(cm))
            if phase == "validation":
                stored = [s for s in sources if (s["dataset"], s["backbone"], s["seed"], s["trained_model"]) == key][0]
                replay = abs(metrics[0]["macro_f1"] - stored["stored_best_validation_macro_f1"]) <= 1e-12
            else:
                rows = per_sample(configs[key].run_dir, clean_record(configs[key].run_dir))
                stored_pred = {r["sample_id"]: int(r["prediction"]) for r in rows}
                replay = all(stored_pred[i] == p for i, p in zip(ids, preds[key][0]))
            name = f"predictions_{dataset}_{backbone}_{model}_seed{seed}.jsonl"
            with (folder / name).open("w") as handle:
                for i, sid in enumerate(ids):
                    handle.write(json.dumps({"sample_id": sid, "label": int(labels[i]), "baseline_prediction": preds[key][0][i],
                                             "switched_prediction": preds[key][1][i]}) + "\n")
            records.append({"dataset": dataset, "backbone": backbone, "trained_model": model, "seed": seed,
                            "samples": len(ids), "baseline_reset": model == MODELS[1], "switched_reset": model == MODELS[0],
                            "baseline": metrics[0], "switched": metrics[1],
                            "delta_macro_f1": metrics[1]["macro_f1"] - metrics[0]["macro_f1"],
                            "delta_accuracy": metrics[1]["accuracy"] - metrics[0]["accuracy"],
                            "replay_matches": bool(replay), "states_unchanged": before == [state_hash(base), state_hash(switched)],
                            "checkpoint_sha256": file_sha256(ckpt_path), "input_tensor_sha256": input_hash.hexdigest(),
                            "predictions_file": name})
        save(folder, "per_checkpoint.json", {"records": records})
        if not all(r["replay_matches"] and r["states_unchanged"] for r in records if r["dataset"] == dataset):
            save(folder, "completion.json", {"aborted": True, "reason": f"replay gate failed on {dataset}", "at": utc_now()})
            raise SystemExit(f"replay gate failed on {dataset}")
        del nets
        torch.cuda.empty_cache()
    summary = {}
    for dataset in DATASETS:
        for backbone in BACKBONES:
            cell = {}
            for model in MODELS:
                sel = [r for r in records if (r["dataset"], r["backbone"], r["trained_model"]) == (dataset, backbone, model)]
                cell[model] = {"baseline_macro_f1": 100 * float(np.mean([r["baseline"]["macro_f1"] for r in sel])),
                               "switched_macro_f1": 100 * float(np.mean([r["switched"]["macro_f1"] for r in sel])),
                               "delta_macro_f1": 100 * float(np.mean([r["delta_macro_f1"] for r in sel])),
                               "seeds_up": sum(1 for r in sel if r["delta_macro_f1"] > 0)}
            a1, a2 = cell[MODELS[0]], cell[MODELS[1]]
            cell["no_reset_dynamics_a2_weights_minus_a1_weights"] = a2["switched_macro_f1"] - a1["baseline_macro_f1"]
            cell["reset_dynamics_a2_weights_minus_a1_weights"] = a2["baseline_macro_f1"] - a1["switched_macro_f1"]
            summary[f"{dataset}/{backbone}"] = cell
    save(folder, "completion.json", {"completed_at": utc_now(), "checkpoints": len(records), "summary": summary,
                                     "total_seconds": time.perf_counter() - started})
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["validation", "test"], required=True)
    run(parser.parse_args().phase)


if __name__ == "__main__":
    main()
