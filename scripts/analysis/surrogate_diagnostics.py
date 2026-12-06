"""Surrogate-factor and gradient-transmission diagnostics for A1 and A2 at T=16 (post hoc; training split; no test reads).

For each dataset (CIFAR10-DVS, DVS-Gesture, HARDVS), seed, and variant (A1, A2), on a fixed seeded subset of 128
training examples, records per LP-SN layer:
  - u = pre-threshold logit (membrane minus threshold; A2: reset-corrected membrane);
  - mean ATan surrogate factor sigma(u) = 1/(1+pi^2 u^2) over all entries and over firing entries (u >= 0);
  - fraction of entries with u > 1 (sigma < 0.092) and with |u| < 0.5 (sigma > 0.288);
  - gradient transmission ||dL/dX|| / ||dL/dS|| of the cross-entropy loss through the layer (dL/dX = K^T(sigma*dL/dS)).
Two states: the selected checkpoint (normalization in evaluation mode) and an initial network drawn with the
run's seed (normalization with batch statistics, as at the start of training; A1 and A2 then share all weights,
so the comparison isolates reset). Dropout is disabled; neurons use their training paths.
Writes evidence/surrogate_diagnostics.json. GPU sharing is acceptable (no timing).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["LPSN_READONLY_FRAME_CACHE"] = "1"

import json
import math
import random
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FRAME_CACHE, SEEDS  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from spikingjelly.activation_based import functional, layer  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import utc_now  # noqa: E402
from experiments.data import DATASET_META, build_dataset  # noqa: E402
from experiments.engine import seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402
from scripts.main_study.measure_gpu_energy import config_for  # noqa: E402

DATASETS = ["cifar10_dvs", "dvs_gesture", "hardvs"]
MODELS = ["lpsn_a1_lif_init", "lpsn_a2_soft"]
N_EXAMPLES = 128


def patched_forward(self, x_seq):
    logits = self.forward_logits(x_seq, include_bias=True)
    acc = self._diag
    u = logits.detach().double()
    s = 1.0 / (1.0 + (math.pi * u) ** 2)
    pos = u >= 0
    acc["n"] += u.numel(); acc["sigma_sum"] += float(s.sum())
    acc["n_pos"] += int(pos.sum()); acc["sigma_pos_sum"] += float(s[pos].sum())
    acc["gt1"] += int((u > 1).sum()); acc["near"] += int((u.abs() < 0.5).sum())
    out = self.surrogate_function(logits)
    if x_seq.requires_grad:
        x_seq.register_hook(lambda g: acc.__setitem__("gx2", acc["gx2"] + float((g.double() ** 2).sum())))
    if out.requires_grad:
        out.register_hook(lambda g: acc.__setitem__("gs2", acc["gs2"] + float((g.double() ** 2).sum())))
    return out


def measure(net, frames, labels, batch, bn_eval):
    net = net.cuda().train()
    for m in net.modules():
        if isinstance(m, (nn.Dropout, layer.Dropout)):
            m.eval()
        if bn_eval and isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
    neurons = [m for m in net.modules() if isinstance(m, LPSpikingNeuron)]
    for m in neurons:
        m._diag = {k: 0 for k in ("n", "sigma_sum", "n_pos", "sigma_pos_sum", "gt1", "near")}
        m._diag.update(gx2=0.0, gs2=0.0)
        m.forward = types.MethodType(patched_forward, m)
    losses = []
    for i in range(0, len(frames), batch):
        x = frames[i:i + batch].cuda(); y = labels[i:i + batch].cuda()
        out = net(x)
        loss = F.cross_entropy(out.mean(0), y)
        loss.backward()
        losses.append(float(loss))
        functional.reset_net(net); net.zero_grad(set_to_none=True)
    layers = []
    for m in neurons:
        a = m._diag
        layers.append({"mean_sigma": a["sigma_sum"] / a["n"], "mean_sigma_firing": a["sigma_pos_sum"] / max(a["n_pos"], 1),
                       "firing_fraction": a["n_pos"] / a["n"], "frac_u_gt_1": a["gt1"] / a["n"], "frac_near": a["near"] / a["n"],
                       "grad_transmission": math.sqrt(a["gx2"] / a["gs2"]) if a["gs2"] > 0 else None})
        del m.forward, m._diag
    return {"layers": layers, "loss": float(np.mean(losses))}


def main() -> None:
    torch.set_num_threads(8)
    records = []
    for ds in DATASETS:
        cfg0, _ = config_for(ds, MODELS[0], SEEDS[0], t=16)
        cfg0 = replace(cfg0, device="cuda:0", num_workers=8, cache_frames=False, frame_cache_root=str(FRAME_CACHE))
        tds, _ = build_dataset(cfg0, "train")
        idx = sorted(random.Random(20261122).sample(range(len(tds)), N_EXAMPLES))
        items = [tds[i] for i in idx]
        frames = torch.stack([it[0] for it in items], dim=0)
        labels = torch.tensor([int(it[1]) for it in items])
        print(json.dumps({"dataset": ds, "examples": len(idx), "frames": list(frames.shape)}), flush=True)
        for seed in SEEDS:
            for model in MODELS:
                cfg, _ = config_for(ds, model, seed, t=16)
                cfg = replace(cfg, device="cuda:0", num_workers=0, cache_frames=False, frame_cache_root=str(FRAME_CACHE))
                net, _, _ = _load_checkpoint(cfg)
                ckpt = measure(net, frames, labels, cfg.batch_size, bn_eval=True)
                seed_everything(seed)   # initial network drawn with the run's seed (identical for A1 and A2)
                net0 = build_model(architecture=cfg.architecture, neuron_name=cfg.model, time_steps=cfg.time_steps,
                                   num_classes=DATASET_META[cfg.dataset]["classes"],
                                   image_size=cfg.image_size, neuron_params=cfg.model_params)
                init = measure(net0, frames, labels, cfg.batch_size, bn_eval=False)
                del net0
                records.append({"dataset": ds, "seed": seed, "model": model, "checkpoint": ckpt, "initial": init,
                                "example_indices": idx})
                print(json.dumps({"dataset": ds, "seed": seed, "model": model,
                                  "ckpt_sigma_firing": [round(l["mean_sigma_firing"], 3) for l in ckpt["layers"]],
                                  "init_sigma_firing": [round(l["mean_sigma_firing"], 3) for l in init["layers"]]}), flush=True)
                del net; torch.cuda.empty_cache()
    summary = {}
    for ds in DATASETS:
        for model in MODELS:
            for state in ("checkpoint", "initial"):
                sel = [r[state] for r in records if r["dataset"] == ds and r["model"] == model]
                hidden = lambda key: float(np.mean([np.mean([l[key] for l in r["layers"][:-1]]) for r in sel]))
                conv = lambda key: float(np.mean([np.mean([l[key] for l in r["layers"][:5]]) for r in sel]))
                summary[f"{ds}/{model}/{state}"] = {
                    "hidden_mean_sigma": hidden("mean_sigma"), "hidden_mean_sigma_firing": hidden("mean_sigma_firing"),
                    "hidden_frac_u_gt_1": hidden("frac_u_gt_1"), "hidden_frac_near": hidden("frac_near"),
                    "hidden_firing_fraction": hidden("firing_fraction"),
                    "conv_mean_sigma_firing": conv("mean_sigma_firing"), "conv_frac_u_gt_1": conv("frac_u_gt_1"),
                    "hidden_grad_transmission": hidden("grad_transmission"),
                    "per_layer_grad_transmission": [float(np.mean([r["layers"][i]["grad_transmission"] for r in sel]))
                                                    for i in range(len(sel[0]["layers"]))],
                    "loss": float(np.mean([r["loss"] for r in sel]))}
    (EVIDENCE / "surrogate_diagnostics.json").write_text(json.dumps({"created_at": utc_now(), "T": 16, "split": "train",
                                                                     "examples_per_dataset": N_EXAMPLES,
                                                                     "summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
