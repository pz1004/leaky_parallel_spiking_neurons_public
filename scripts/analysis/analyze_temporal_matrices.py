"""Structure of learned temporal operators (CPU). Writes evidence/temporal_matrices.json and .csv.

- Trained PSN matrices (VGG-Small T=32 both datasets; half-VGG and ResNet-18 T=32): anti-causal |W| share,
  diagonal share, non-Toeplitz variance share, row sums, lag means; the same for learned-minus-initial
  (initial weights rebuilt by replicating command_train), plus correlation with the initialization.
- A3 / fixed-kernel-residual / learned-kernel-residual: learned (tau, alpha) per layer, residual size and structure.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import ARCHITECTURE_RUNS, COMPONENT_RUNS, EVIDENCE, NATIVE, SEEDS  # noqa: E402

import torch  # noqa: E402

from experiments.config import ExperimentConfig, load_config, utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import make_loader, seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402

T = 32
CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11}


def initial_state(run_dir: Path) -> dict[str, torch.Tensor]:
    config = load_config(run_dir / "config.yml")
    config = ExperimentConfig.from_mapping({**asdict(config), "device": "cpu", "num_workers": 0,
                                            "condition": asdict(config.condition)})
    seed_everything(config.seed)
    train_dataset, _ = build_dataset(config, "train")
    validation_dataset, _ = build_dataset(config, "val")
    make_loader(train_dataset, config, shuffle=True)
    make_loader(validation_dataset, config, shuffle=False)
    net = build_model(architecture=config.architecture, neuron_name=config.model, time_steps=config.time_steps,
                      num_classes=CLASSES[config.dataset], image_size=config.image_size, neuron_params=config.model_params)
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def matrix_stats(W: torch.Tensor) -> dict:
    W = W.double()
    A = W.abs()
    n = W.shape[0]
    up = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    eye = torch.eye(n, dtype=torch.bool)
    total_var = ((W - W.mean()) ** 2).sum()
    resid = sum(((torch.diagonal(W, offset=k) - torch.diagonal(W, offset=k).mean()) ** 2).sum() for k in range(-(n - 1), n))
    return {
        "anticausal_abs_share": float(A[up].sum() / A.sum()),
        "diagonal_abs_share": float(A[eye].sum() / A.sum()),
        "non_toeplitz_var_share": float(resid / total_var),
        "mean_row_sum": float(W.sum(1).mean()),
        "lag0_mean": float(torch.diagonal(W, 0).mean()),
        "lag1_past_mean": float(torch.diagonal(W, -1).mean()),
        "lag1_future_mean": float(torch.diagonal(W, 1).mean()),
        "entry_sd": float(W.std()),
        # recency: share of the causal absolute weight on lags 0-2 (iid: 0.176 at T=32; K at tau=2: 0.887)
        "recent_lag_share_causal": float(sum(torch.diagonal(A, offset=-k).sum() for k in range(3))
                                         / torch.tril(A).sum()),
    }


def kernel(tau: float, alpha: float) -> torch.Tensor:
    lam = 1 - 1 / tau
    t = torch.arange(T, dtype=torch.float64)
    d = t[:, None] - t[None, :]
    return alpha * lam ** d.clamp(min=0) * (d >= 0)


def psn_runs() -> list[tuple[str, str, Path]]:
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for s in SEEDS:
            out.append((ds, "vgg_small", NATIVE / ds / "psn" / "T32" / f"seed_{s}"))
            for arch in ("vgg_small_half", "spiking_resnet18"):
                out.append((ds, arch, ARCHITECTURE_RUNS / ds / arch / "psn" / "T32" / f"seed_{s}"))
    return out


def main() -> None:
    rows = []
    iid = {"anticausal_abs_share": (T * (T - 1) / 2) / T ** 2, "diagonal_abs_share": 1 / T,
           # non_toeplitz_var_share: expectation of the centered within-lag share
           "non_toeplitz_var_share": (T - 1) ** 2 / (T ** 2 - 1), "kaiming_bound": 1 / math.sqrt(T),
           "kaiming_sd": 1 / math.sqrt(3 * T)}
    for ds, arch, run_dir in psn_runs():
        trained = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        init = initial_state(run_dir)
        keys = [k for k, v in trained.items() if k.endswith(".weight") and tuple(v.shape) == (T, T)]
        for index, key in enumerate(keys):
            W, W0 = trained[key].double(), init[key].double()
            st, s0, dl = matrix_stats(W), matrix_stats(W0), matrix_stats(W - W0)
            rows.append({"kind": "psn", "dataset": ds, "architecture": arch, "seed": int(run_dir.name.split("_")[1]),
                         "layer": key, "layer_index": index, "n_layers": len(keys),
                         **{f"trained_{k}": v for k, v in st.items()},
                         **{f"init_{k}": v for k, v in s0.items()},
                         **{f"delta_{k}": v for k, v in dl.items()},
                         "corr_trained_init": float(torch.corrcoef(torch.stack([W.flatten(), W0.flatten()]))[0, 1]),
                         "relative_change": float((W - W0).norm() / W0.norm()),
                         "frac_abs_above_init_bound": float((W.abs() > iid["kaiming_bound"]).double().mean())})
    for cond in ("lpsn_a3_kernel", "lpsn_a4a_frozen_bias", "lpsn_fixed_kernel_residual"):
        for ds in ("cifar10_dvs", "dvs_gesture"):
            for s in SEEDS:
                run_dir = COMPONENT_RUNS / ds / cond / "T32" / f"seed_{s}"
                sd = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"]
                layers = [k[: -len("log_tau")] for k in sd if k.endswith("log_tau")]
                for index, pre in enumerate(layers):
                    tau = max(math.exp(float(sd[pre + "log_tau"])), 1 + 1e-6)
                    alpha = float(sd[pre + "alpha"])
                    K = kernel(tau, alpha)
                    row = {"kind": cond, "dataset": ds, "architecture": "vgg_small", "seed": s, "layer": pre.rstrip("."),
                           "layer_index": index, "n_layers": len(layers), "tau": tau, "alpha": alpha,
                           "lambda": 1 - 1 / tau, "kernel_row_sum_T": float(K[-1].sum()), "kernel_first_step_gain": alpha}
                    if pre + "delta_W" in sd and cond != "lpsn_a3_kernel":
                        dW = sd[pre + "delta_W"].double() * torch.tril(torch.ones(T, T, dtype=torch.float64))
                        W = K + dW
                        row.update({"residual_rel_norm": float(dW.norm() / K.norm()),
                                    **{f"effective_{k}": v for k, v in matrix_stats(W).items()},
                                    **{f"kernel_{k}": v for k, v in matrix_stats(K).items()},
                                    "effective_lag_profile_0_4": [float(torch.diagonal(W, -k).mean()) for k in range(5)],
                                    "kernel_lag_profile_0_4": [float(torch.diagonal(K, -k).mean()) for k in range(5)]})
                    rows.append(row)
    path = EVIDENCE / "temporal_matrices.json"
    summary = {}
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else float("nan")
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for arch in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            sel = [r for r in rows if r["kind"] == "psn" and r["dataset"] == ds and r["architecture"] == arch]
            hidden = [r for r in sel if r["layer_index"] < r["n_layers"] - 1]
            out_layer = [r for r in sel if r["layer_index"] == r["n_layers"] - 1]
            key = f"psn/{ds}/{arch}"
            summary[key] = {f"hidden_{m}": mean(r[m] for r in hidden) for m in (
                "trained_anticausal_abs_share", "trained_diagonal_abs_share", "trained_non_toeplitz_var_share",
                "trained_mean_row_sum", "trained_lag0_mean", "trained_entry_sd", "init_entry_sd",
                "delta_anticausal_abs_share", "delta_diagonal_abs_share", "delta_non_toeplitz_var_share",
                "corr_trained_init", "relative_change", "frac_abs_above_init_bound",
                "trained_recent_lag_share_causal", "init_recent_lag_share_causal", "delta_recent_lag_share_causal")}
            summary[key].update({f"output_{m}": mean(r[m] for r in out_layer) for m in (
                "trained_anticausal_abs_share", "trained_mean_row_sum", "corr_trained_init", "relative_change")})
            for m in ("trained_anticausal_abs_share", "trained_non_toeplitz_var_share", "corr_trained_init"):
                vals = [r[m] for r in hidden]
                summary[key][f"hidden_{m}_range"] = [min(vals), max(vals)]
        for cond in ("lpsn_a3_kernel", "lpsn_a4a_frozen_bias", "lpsn_fixed_kernel_residual"):
            sel = [r for r in rows if r["kind"] == cond and r["dataset"] == ds]
            conv = [r for r in sel if r["layer_index"] < 5]
            fc = [r for r in sel if r["layer_index"] == 5]
            outl = [r for r in sel if r["layer_index"] == 6]
            entry = {"conv_tau_median": sorted(r["tau"] for r in conv)[len(conv) // 2],
                     "conv_tau_range": [min(r["tau"] for r in conv), max(r["tau"] for r in conv)],
                     "conv_frac_tau_below_2": mean(1.0 if r["tau"] < 2 else 0.0 for r in conv),
                     "hidden_fc_tau_range": [min(r["tau"] for r in fc), max(r["tau"] for r in fc)],
                     "output_tau_range": [min(r["tau"] for r in outl), max(r["tau"] for r in outl)],
                     "conv_alpha_range": [min(r["alpha"] for r in conv), max(r["alpha"] for r in conv)],
                     "conv_alpha_median": sorted(r["alpha"] for r in conv)[len(conv) // 2],
                     "conv_tau_at_lower_bound": sum(1 for r in conv if r["tau"] < 1 + 1e-5),
                     "conv_layers": len(conv),
                     "conv_row_sum_median": sorted(r["kernel_row_sum_T"] for r in conv)[len(conv) // 2],
                     "hidden_fc_alpha_range": [min(r["alpha"] for r in fc), max(r["alpha"] for r in fc)],
                     "output_alpha_range": [min(r["alpha"] for r in outl), max(r["alpha"] for r in outl)]}
            if cond != "lpsn_a3_kernel":
                entry.update({"residual_rel_norm_median": sorted(r["residual_rel_norm"] for r in sel)[len(sel) // 2],
                              "effective_diagonal_abs_share_mean": mean(r["effective_diagonal_abs_share"] for r in sel),
                              "kernel_diagonal_abs_share_mean": mean(r["kernel_diagonal_abs_share"] for r in sel),
                              "effective_anticausal_abs_share_mean": mean(r["effective_anticausal_abs_share"] for r in sel),
                              "effective_non_toeplitz_var_share_mean": mean(r["effective_non_toeplitz_var_share"] for r in sel)})
            summary[f"{cond}/{ds}"] = entry
    path.write_text(json.dumps({"created_at": utc_now(), "iid_reference": iid, "summary": summary, "rows": rows}, indent=2))
    flat = [r for r in rows if r["kind"] == "psn"]
    with (EVIDENCE / "temporal_matrices_psn.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0].keys()))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps({"iid": iid, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
