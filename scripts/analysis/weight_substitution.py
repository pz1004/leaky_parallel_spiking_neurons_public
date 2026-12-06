"""Post hoc weight-substitution diagnostics on the complete validation splits (no retraining, no test reads).

(1) PSN, VGG-Small T=32, both smaller datasets, five seeds: replace each trained temporal matrix W by its
    initial value W0 (rebuilt from the seed), keeping the learned bias; and replace both W and b by their
    initial values. Measures whether the learned changes to PSN's temporal matrices matter for the fitted network.
(2) Fixed kernel + causal residual (K+R) and learned kernel + residual (K_learned+R), five seeds: set the learned
    residual Delta W to zero, leaving the (fixed or learned) exponential kernel. Measures how much the fitted
    networks rely on the residual.
All spatial weights and normalization statistics stay fixed; networks in evaluation mode.
Writes evidence/weight_substitution.json. GPU sharing is acceptable (no timing).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["LPSN_READONLY_FRAME_CACHE"] = "1"

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import COMPONENT_RUNS, EVIDENCE, FRAME_CACHE, NATIVE, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from scripts.analysis.analyze_temporal_matrices import initial_state  # noqa: E402
from experiments.config import load_config, utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import make_loader  # noqa: E402
from experiments.model import build_model  # noqa: E402

CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11}


def macro_f1(y, p, k):
    f1 = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def load(run_dir: Path):
    cfg = load_config(run_dir / "config.yml")
    cfg = replace(cfg, device="cuda:0", num_workers=4, frame_cache_root=str(FRAME_CACHE), cache_frames=True)
    net = build_model(architecture=cfg.architecture, neuron_name=cfg.model, time_steps=cfg.time_steps,
                      num_classes=CLASSES[cfg.dataset], image_size=cfg.image_size, neuron_params=cfg.model_params)
    sd = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    net.load_state_dict(sd, strict=True)
    return cfg, net, sd


def evaluate(cfg, net, loader):
    net = net.cuda().eval()
    ys, ps = [], []
    with torch.inference_mode():
        for frames, labels, ids, stats in loader:
            out = net(frames.cuda())
            functional.reset_net(net)
            ps.append(out.mean(0).argmax(-1).cpu().numpy()); ys.append(labels.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"accuracy": float(np.mean(y == p)), "macro_f1": macro_f1(y, p, CLASSES[cfg.dataset]), "examples": int(len(y))}


def main() -> None:
    torch.set_num_threads(8)
    records = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        loader = None
        for s in SEEDS:
            run = NATIVE / ds / "psn" / "T32" / f"seed_{s}"
            cfg, net, sd = load(run)
            if loader is None:
                vds, _ = build_dataset(cfg, "val")
                loader = make_loader(vds, cfg, shuffle=False)
            base = evaluate(cfg, net, loader)
            init = initial_state(run)
            keys = [k for k, v in sd.items() if k.endswith(".weight") and tuple(v.shape) == (32, 32)]
            bias_keys = [k[: -len("weight")] + "bias" for k in keys]
            sub = dict(sd); sub.update({k: init[k] for k in keys})
            net.load_state_dict(sub, strict=True); w0 = evaluate(cfg, net, loader)
            sub.update({k: init[k] for k in bias_keys if k in init})
            net.load_state_dict(sub, strict=True); w0b0 = evaluate(cfg, net, loader)
            records.append({"kind": "psn_W_to_W0", "dataset": ds, "seed": s, "layers": len(keys), "trained": base,
                            "W0_learned_bias": w0, "W0_b0": w0b0})
            print(json.dumps(records[-1]), flush=True)
            del net; torch.cuda.empty_cache()
        for cond in ("lpsn_fixed_kernel_residual", "lpsn_a4a_frozen_bias"):
            for s in SEEDS:
                run = COMPONENT_RUNS / ds / cond / "T32" / f"seed_{s}"
                cfg, net, sd = load(run)
                base = evaluate(cfg, net, loader)
                sub = {k: (torch.zeros_like(v) if k.endswith("delta_W") else v) for k, v in sd.items()}
                net.load_state_dict(sub, strict=True); zero = evaluate(cfg, net, loader)
                records.append({"kind": f"{cond}_residual_to_zero", "dataset": ds, "seed": s, "trained": base, "residual_zero": zero})
                print(json.dumps(records[-1]), flush=True)
                del net; torch.cuda.empty_cache()
    summary = {}
    for kind in sorted({r["kind"] for r in records}):
        for ds in ("cifar10_dvs", "dvs_gesture"):
            sel = [r for r in records if r["kind"] == kind and r["dataset"] == ds]
            if not sel:
                continue
            alt = [k for k in sel[0] if k not in ("kind", "dataset", "seed", "layers", "trained")]
            entry = {"trained_macro_f1": float(np.mean([100 * r["trained"]["macro_f1"] for r in sel]))}
            for a in alt:
                d = [100 * (r[a]["macro_f1"] - r["trained"]["macro_f1"]) for r in sel]
                entry[f"{a}_macro_f1"] = float(np.mean([100 * r[a]["macro_f1"] for r in sel]))
                entry[f"{a}_delta"] = float(np.mean(d)); entry[f"{a}_delta_range"] = [float(min(d)), float(max(d))]
            summary[f"{kind}/{ds}"] = entry
    (EVIDENCE / "weight_substitution.json").write_text(json.dumps({"created_at": utc_now(), "split": "validation",
                                                                   "summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
