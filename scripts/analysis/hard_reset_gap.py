"""Hard-reset reference-history gap on the LP-SN layer inputs of the VGG-Small A2 networks (GPU, inference only).

Usage: hard_reset_gap.py [--output FILE]

For CIFAR10-DVS and DVS-Gesture at T=32 and the five primary seeds, two states of each A2 network are measured on the
complete validation split:
  - the selected checkpoint (normalization and dropout in evaluation mode);
  - the initial network drawn with the run's seed (normalization with batch statistics, as at the start of training;
    dropout disabled), as in the surrogate-factor diagnostic.
At every LP-SN layer the layer input X drives a hard-reset LIF reference with the layer's own leak lambda, gain alpha,
and threshold V_th:  H[t] = lambda V[t-1] + alpha X[t],  S[t] = 1[H[t] >= V_th],  V[t] = (1 - S[t]) H[t].
Its spike history gives A2's corrected membrane KX - c(S) (c: the detached soft-reset correction with beta = V_th), and
the gap D[t] = KX - c(S) - H[t] is checked against the closed form
  D[t] = sum_{s' < t, S[s'] = 1} lambda^(t - s') (H[s'] - V_th)  >= 0.
All gap arithmetic is float64. The selected checkpoints must reproduce their recorded validation macro-F1.
No test-split reads. The networks are the main-study runs (NATIVE in scripts/common/paths.py); frames come read-only
from the frame cache (FRAME_CACHE). Writes the record to --output (default evidence/hard_reset_gap.json).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["LPSN_READONLY_FRAME_CACHE"] = "1"

import argparse
import hashlib
import json
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FRAME_CACHE, NATIVE, REPOSITORY, SEEDS, training_source_hashes  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from spikingjelly.activation_based import functional, layer  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import file_sha256, load_config, stable_hash, utc_now  # noqa: E402
from experiments.data import DATASET_META, build_dataset  # noqa: E402
from experiments.engine import confusion_metrics, make_loader, seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402
from experiments.release_paths import portable_path  # noqa: E402
from lpsn_neuron import LPSpikingNeuron, build_causal_exp_kernel, soft_reset_correction  # noqa: E402

DATASETS = ["cifar10_dvs", "dvs_gesture"]
MODEL = "lpsn_a2_soft"
T = 32
CHUNK = 4                    # examples per float64 block inside a layer
CLOSED_FORM_TOL = 1e-9       # float64 agreement required between the operator gap and the closed form


def new_acc() -> dict:
    return {"elements": 0, "gap_sum": 0.0, "gap_sq_sum": 0.0, "gap_max": 0.0, "spikes": 0, "overshoot_sum": 0.0,
            "max_abs_diff": 0.0, "min_operator_gap": float("inf"), "min_closed_gap": float("inf")}


@torch.no_grad()
def accumulate(x_seq: torch.Tensor, module: LPSpikingNeuron, acc: dict) -> None:
    steps = x_seq.shape[0]
    log_tau = module.log_tau.detach().double()
    alpha = module.alpha.detach().double()
    vth = float(module.v_threshold)
    lam = 1.0 - 1.0 / torch.exp(log_tau).clamp(min=1.0 + 1e-6)   # the kernel's own leak (same clamp)
    kernel = build_causal_exp_kernel(steps, log_tau, alpha)        # float64 [T, T]
    beta = torch.tensor(vth, dtype=torch.float64, device=x_seq.device)
    for b0 in range(0, x_seq.shape[1], CHUNK):
        x = x_seq[:, b0:b0 + CHUNK].double()
        v = torch.zeros_like(x[0])
        d = torch.zeros_like(x[0])
        h_all, s_all, d_all = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
        for t in range(steps):
            h = lam * v + alpha * x[t]
            s = (h >= vth).to(torch.float64)
            over = (h - vth) * s
            h_all[t], s_all[t], d_all[t] = h, s, d
            acc["overshoot_sum"] += float(over.sum())
            acc["spikes"] += int(s.sum())
            d = lam * (d + over)
            v = h * (1.0 - s)
        corrected = (kernel @ x.reshape(steps, -1)).reshape(x.shape) - soft_reset_correction(s_all, log_tau, beta)
        operator_gap = corrected - h_all
        acc["max_abs_diff"] = max(acc["max_abs_diff"], float((operator_gap - d_all).abs().max()))
        acc["min_operator_gap"] = min(acc["min_operator_gap"], float(operator_gap.min()))
        acc["min_closed_gap"] = min(acc["min_closed_gap"], float(d_all.min()))
        acc["elements"] += d_all.numel()
        acc["gap_sum"] += float(d_all.sum())
        acc["gap_sq_sum"] += float((d_all * d_all).sum())
        acc["gap_max"] = max(acc["gap_max"], float(d_all.max()))
        del x, h_all, s_all, d_all, corrected, operator_gap


def attach(net: nn.Module) -> tuple[list, dict]:
    accs, handles = {}, []
    for name, module in net.named_modules():
        if isinstance(module, LPSpikingNeuron):
            accs[name] = new_acc()
            handles.append(module.register_forward_pre_hook(
                lambda m, inputs, _name=name: accumulate(inputs[0], m, accs[_name])))
    return handles, accs


def set_state(net: nn.Module, state: str) -> None:
    net.eval()
    if state == "initial":           # batch statistics in normalization, as at the start of training; dropout off
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.train()
            if isinstance(m, (nn.Dropout, layer.Dropout)):
                m.eval()


def summarize_layers(accs: dict) -> list[dict]:
    rows = []
    for name, a in accs.items():
        rows.append({"layer": name, "elements": a["elements"], "mean_gap": a["gap_sum"] / a["elements"],
                     "rms_gap": (a["gap_sq_sum"] / a["elements"]) ** 0.5, "max_gap": a["gap_max"],
                     "spike_fraction": a["spikes"] / a["elements"],
                     "mean_overshoot": a["overshoot_sum"] / a["spikes"] if a["spikes"] else 0.0,
                     "max_abs_operator_minus_closed": a["max_abs_diff"], "min_operator_gap": a["min_operator_gap"],
                     "min_closed_gap": a["min_closed_gap"]})
    return rows


def recorded_val_macro_f1(run_dir: Path, epoch: int) -> float:
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("epoch") == epoch:
            return float(row["validation"]["macro_f1"])
    raise RuntimeError(f"no metrics row for epoch {epoch} in {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-reset gap of the VGG-Small A2 networks on the validation split "
                                                 "(GPU, inference only).")
    parser.add_argument("--output", type=Path, default=EVIDENCE / "hard_reset_gap.json",
                        help="output record (default: evidence/hard_reset_gap.json)")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(8)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    runs, problems = [], []
    for ds in DATASETS:
        nets = []
        for seed in SEEDS:
            rd = NATIVE / ds / MODEL / f"T{T}" / f"seed_{seed}"
            cfg = load_config(rd / "config.yml")
            cfg = replace(cfg, output_root=str(rd.parents[4]), frame_cache_root=str(FRAME_CACHE), cache_frames=True,
                          num_workers=4, device="cuda:0")
            if cfg.run_dir != rd or cfg.model != MODEL or cfg.time_steps != T or cfg.architecture != "vgg_small":
                raise RuntimeError(f"unexpected run configuration at {rd}")
            selected, ckpt, ckpt_path = _load_checkpoint(cfg)
            seed_everything(seed)           # initial network drawn with the run's seed
            initial = build_model(architecture=cfg.architecture, neuron_name=cfg.model, time_steps=cfg.time_steps,
                                  num_classes=DATASET_META[cfg.dataset]["classes"], image_size=cfg.image_size,
                                  neuron_params=cfg.model_params)
            for state, net in (("selected", selected), ("initial", initial)):
                net.to(cfg.device)
                set_state(net, state)
                handles, accs = attach(net)
                nets.append({"seed": seed, "state": state, "net": net, "handles": handles, "accs": accs, "cfg": cfg,
                             "run_dir": rd, "ckpt": ckpt, "ckpt_path": ckpt_path, "predictions": []})
        cfg0 = nets[0]["cfg"]
        dataset, _ = build_dataset(cfg0, "val")
        ids, labels_all = [], []
        with torch.no_grad():
            for frames, labels, batch_ids, _stats in make_loader(dataset, cfg0, shuffle=False):
                frames = frames.to(cfg0.device)
                ids.extend(batch_ids)
                labels_all.append(labels.numpy())
                for item in nets:
                    out = item["net"](frames)
                    item["predictions"].append(out.mean(0).argmax(1).cpu().numpy())
                    functional.reset_net(item["net"])
        labels_all = np.concatenate(labels_all)
        classes = DATASET_META[ds]["classes"]
        for item in nets:
            for h in item["handles"]:
                h.remove()
            layers = summarize_layers(item["accs"])
            record = {"dataset": ds, "seed": item["seed"], "state": item["state"], "split": "validation",
                      "samples": len(ids), "layers": layers,
                      "layer_mean_gap": float(np.mean([r["mean_gap"] for r in layers])),
                      "layer_mean_overshoot": float(np.mean([r["mean_overshoot"] for r in layers])),
                      "layers_without_spikes": sum(1 for r in layers if r["spike_fraction"] == 0.0)}
            if item["state"] == "selected":
                pred = np.concatenate(item["predictions"])
                confusion = np.zeros((classes, classes), dtype=np.int64)
                np.add.at(confusion, (labels_all, pred), 1)
                f1 = confusion_metrics(confusion)["macro_f1"]
                epoch = int(item["ckpt"]["epoch"])
                recorded = recorded_val_macro_f1(item["run_dir"], epoch)
                record.update({"checkpoint": portable_path(Path(item["ckpt_path"]).resolve()),
                               "checkpoint_sha256": file_sha256(item["ckpt_path"]), "checkpoint_epoch": epoch,
                               "validation_macro_f1": f1, "recorded_validation_macro_f1": recorded})
                if abs(f1 - recorded) > 1e-9:
                    problems.append(f"{ds} seed {item['seed']}: validation macro-F1 {f1} != recorded {recorded}")
            for r in layers:
                if r["max_abs_operator_minus_closed"] > CLOSED_FORM_TOL:
                    problems.append(f"{ds} seed {item['seed']} {item['state']} {r['layer']}: operator and closed-form gap "
                                    f"differ by {r['max_abs_operator_minus_closed']:.3e}")
                if r["min_closed_gap"] < 0.0:
                    problems.append(f"{ds} seed {item['seed']} {item['state']} {r['layer']}: negative closed-form gap")
            runs.append(record)
            print(json.dumps({"dataset": ds, "seed": item["seed"], "state": item["state"],
                              "layer_mean_gap": round(record["layer_mean_gap"], 4),
                              "layer_mean_overshoot": round(record["layer_mean_overshoot"], 4),
                              "val_f1": round(record.get("validation_macro_f1", float("nan")), 6)}), flush=True)
        sample_hash = stable_hash(ids)
        for r in runs:
            if r["dataset"] == ds:
                r["sample_ids_sha256"] = sample_hash
        del nets
        torch.cuda.empty_cache()
    def spread(vals: list[float]) -> dict:
        return {"mean": st.mean(vals), "min": min(vals), "max": max(vals)}

    summary = {}
    for ds in DATASETS:
        for state in ("initial", "selected"):
            sel = [r for r in runs if r["dataset"] == ds and r["state"] == state]
            if any(len(r["layers"]) != 7 for r in sel):
                raise RuntimeError("VGG-Small has seven LP-SN layers: five convolutional, hidden FC, output")
            entry = {key: spread([r[key] for r in sel]) for key in ("layer_mean_gap", "layer_mean_overshoot")}
            # layer groups: the five convolutional blocks, the hidden fully connected layer, the output layer
            for group, idx in (("conv", range(5)), ("hidden_fc", [5]), ("output", [6])):
                for stat in ("mean_gap", "mean_overshoot"):
                    entry[f"{group}_{stat}"] = spread([st.mean(r["layers"][i][stat] for i in idx) for r in sel])
            entry["by_layer"] = [{"layer": sel[0]["layers"][i]["layer"],
                                  "mean_gap": spread([r["layers"][i]["mean_gap"] for r in sel]),
                                  "mean_overshoot": spread([r["layers"][i]["mean_overshoot"] for r in sel]),
                                  "spike_fraction": spread([r["layers"][i]["spike_fraction"] for r in sel])}
                                 for i in range(7)]
            entry["layers_without_spikes"] = [r["layers_without_spikes"] for r in sel]
            summary[f"{ds}/{state}"] = entry
    worst = max(l["max_abs_operator_minus_closed"] for r in runs for l in r["layers"])
    script = Path(__file__).resolve().relative_to(REPOSITORY).as_posix()
    result = {"created_at": utc_now(), "script": script, "script_sha256": script_sha,
              "training_source_sha256": training_source_hashes(), "model": MODEL, "architecture": "vgg_small",
              "time_steps": T, "seeds": SEEDS,
              "split": "validation", "float64_gap": True, "closed_form_tolerance": CLOSED_FORM_TOL,
              "max_abs_operator_minus_closed": worst, "problems": problems, "summary": summary, "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_layer"} for k, v in summary.items()}, indent=1))
    print(json.dumps({"max_abs_operator_minus_closed": worst, "problems": problems}))
    if problems:
        raise SystemExit("checks failed; see problems in " + str(args.output))


if __name__ == "__main__":
    main()
