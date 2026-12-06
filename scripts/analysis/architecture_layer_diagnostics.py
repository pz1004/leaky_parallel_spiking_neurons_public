"""Validation-split neuronal activity at T=32 for PSN/A1/A2 on VGG-Small, half-VGG and ResNet-18 (GPU, inference only).

Reuses the LayerDiagnostics collector of scripts/main_study/diagnose_checkpoints.py (firing, duty>=90%, adjacent spike
pairs, threshold-relative margin histogram, detached A2 reset correction). Writes evidence/architecture_layers/*.json and
summary.json.
GPU sharing with training is acceptable (no timing). No test-set forward passes.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["LPSN_READONLY_FRAME_CACHE"] = "1"

import json
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import ARCHITECTURE_RUNS, EVIDENCE, FRAME_CACHE, NATIVE, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import file_sha256, load_config, stable_hash, utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import make_loader, seed_everything  # noqa: E402
from scripts.main_study.diagnose_checkpoints import LayerDiagnostics  # noqa: E402

OUT = EVIDENCE / "architecture_layers"
MODELS = ["psn", "lpsn_a1_lif_init", "lpsn_a2_soft"]


def run_dir(ds, arch, model, seed):
    if arch == "vgg_small":
        return NATIVE / ds / model / "T32" / f"seed_{seed}"
    return ARCHITECTURE_RUNS / ds / arch / model / "T32" / f"seed_{seed}"


def summarize(rows: dict, arch: str) -> dict:
    names = list(rows)
    def rate(r, k):
        return r[k] / max(r["units"] if k.startswith("sustained") else r["elements"] if k == "spikes" else r["consecutive_pairs"], 1)
    out = {"layers": len(names)}
    hidden = names[:-1]
    out["hidden_firing"] = st.mean(rows[n]["spikes"] / rows[n]["elements"] for n in hidden)
    out["hidden_duty90"] = st.mean(rows[n]["sustained_nine_tenths"] / rows[n]["units"] for n in hidden)
    out["hidden_pairs"] = st.mean(rows[n]["consecutive_spikes"] / rows[n]["consecutive_pairs"] for n in hidden)
    out["hidden_correction"] = st.mean(rows[n]["correction_sum"] / rows[n]["elements"] for n in hidden)
    out["hidden_saturation_margin_gt1"] = st.mean(sum(rows[n]["histogram"][10:]) / rows[n]["elements"] for n in hidden)
    out["hidden_near_threshold"] = st.mean((rows[n]["histogram"][8] + rows[n]["histogram"][9]) / rows[n]["elements"] for n in hidden)
    if arch == "spiking_resnet18":
        post = [n for n in hidden if n.endswith("spike2")]
        pre = [n for n in hidden if n.endswith("spike1")]
        for label, sel in (("post_addition", post), ("in_block", pre)):
            if sel:
                out[f"{label}_firing"] = st.mean(rows[n]["spikes"] / rows[n]["elements"] for n in sel)
                out[f"{label}_correction"] = st.mean(rows[n]["correction_sum"] / rows[n]["elements"] for n in sel)
                out[f"{label}_duty90"] = st.mean(rows[n]["sustained_nine_tenths"] / rows[n]["units"] for n in sel)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    for ds in ("dvs_gesture", "cifar10_dvs"):
        for arch in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            for model in MODELS:
                for seed in SEEDS:
                    target = OUT / f"layers_{ds}_{arch}_{model}_T32_seed{seed}.json"
                    if target.exists():
                        continue
                    rd = run_dir(ds, arch, model, seed)
                    cfg = load_config(rd / "config.yml")
                    cfg = replace(cfg, output_root=str(rd.parents[4 if arch == "vgg_small" else 5]),
                                  frame_cache_root=str(FRAME_CACHE), cache_frames=True, num_workers=4, device="cuda:0")
                    if cfg.run_dir != rd:
                        raise RuntimeError(f"run_dir mismatch {cfg.run_dir} != {rd}")
                    seed_everything(seed)
                    dataset, split = build_dataset(cfg, "val")
                    net, _, ckpt = _load_checkpoint(cfg)
                    collector = LayerDiagnostics(net)
                    seen = []
                    with torch.inference_mode():
                        for frames, labels, ids, stats in make_loader(dataset, cfg, shuffle=False):
                            net(frames.to(cfg.device)); functional.reset_net(net); seen.extend(ids)
                    collector.close()
                    target.write_text(json.dumps({"created_at": utc_now(), "dataset": ds, "architecture": arch, "model": model,
                                                  "seed": seed, "time_steps": 32, "split": "validation", "samples": len(seen),
                                                  "sample_ids_sha256": stable_hash(seen), "checkpoint_sha256": file_sha256(ckpt),
                                                  "layers": collector.rows, "summary": summarize(collector.rows, arch)}, indent=1))
                    print(json.dumps({"done": target.name}), flush=True)
                    del net, collector; torch.cuda.empty_cache()
    summary = {}
    for ds in ("dvs_gesture", "cifar10_dvs"):
        for arch in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            for model in MODELS:
                files = [json.loads((OUT / f"layers_{ds}_{arch}_{model}_T32_seed{s}.json").read_text())["summary"] for s in SEEDS]
                summary[f"{ds}/{arch}/{model}"] = {k: st.mean(f[k] for f in files) for k in files[0]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
