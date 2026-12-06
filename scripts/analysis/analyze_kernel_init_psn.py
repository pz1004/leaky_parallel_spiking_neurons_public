"""Learned temporal operators of kernel-initialized PSN (initialization control) and a validation-split weight
substitution (post hoc; no test reads; GPU sharing acceptable).

For every dataset whose five kernel-initialized PSN trainings are complete (VGG-Small, T=32):
  - per LP-SN layer, the trained operator W = K + Delta W (dense) and bias b: anti-causal, diagonal, non-Toeplitz,
    and recency shares (definitions as for PSN in analyze_temporal_matrices.py), relative deviation
    ||Delta W|| / ||K||, correlation of W with K, and mean |b + V_th|;
  - validation macro-F1 of the fitted network and of the same network with W reset to K and b to -V_th in every
    layer, i.e. with A1's temporal operator (spatial weights and normalization statistics fixed, evaluation mode).
Writes evidence/kernel_init_psn_operators.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.weight_substitution import build_dataset, evaluate, load, make_loader, torch, utc_now  # noqa: E402
from scripts.analysis.analyze_temporal_matrices import matrix_stats  # noqa: E402
from scripts.common.paths import EVIDENCE, SEEDS  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402

KERNEL_INIT = json.loads((EVIDENCE / "protocol_kernel_init.json").read_text())


def main() -> None:
    torch.set_num_threads(8)
    records, layers = [], []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        runs = {r["seed"]: Path(r["run_dir"]) for r in KERNEL_INIT["runs"] if r["dataset"] == ds}
        if not all((runs[s] / "train_result.json").exists() for s in SEEDS):
            print(f"{ds}: trainings incomplete; skipped", flush=True)
            continue
        loader = None
        for s in SEEDS:
            cfg, net, sd = load(runs[s])
            if loader is None:
                vds, _ = build_dataset(cfg, "val")
                loader = make_loader(vds, cfg, shuffle=False)
            neurons = [(n, m) for n, m in net.named_modules() if isinstance(m, LPSpikingNeuron)]
            for index, (name, m) in enumerate(neurons):
                with torch.no_grad():
                    W = m.effective_weight().detach().double().cpu()
                    b = m.effective_bias().detach().double().cpu().flatten()
                    dW = (m.delta_W * m.residual_mask_tensor).detach().double().cpu()
                    K = W - dW
                st = matrix_stats(W)
                layers.append({"dataset": ds, "seed": s, "layer": name, "layer_index": index, "n_layers": len(neurons),
                               **{f"trained_{k}": v for k, v in st.items()},
                               **{f"delta_{k}": v for k, v in matrix_stats(dW).items()},
                               "relative_deviation": float(dW.norm() / K.norm()),
                               "corr_W_K": float(torch.corrcoef(torch.stack([W.flatten(), K.flatten()]))[0, 1]),
                               "mean_abs_bias_shift": float((b + m.v_threshold).abs().mean()),
                               "bias_range": [float(b.min()), float(b.max())]})
            base = evaluate(cfg, net, loader)
            sub = dict(sd)
            for name, m in neurons:
                sub[f"{name}.delta_W"] = torch.zeros_like(sd[f"{name}.delta_W"])
                sub[f"{name}.bias"] = torch.full_like(sd[f"{name}.bias"], -float(m.v_threshold))
            net.load_state_dict(sub, strict=True)
            reverted = evaluate(cfg, net, loader)
            records.append({"dataset": ds, "seed": s, "trained": base, "W_to_K_b_to_minus_vth": reverted})
            print(json.dumps(records[-1]), flush=True)
            del net
            torch.cuda.empty_cache()
    summary = {}
    for ds in sorted({r["dataset"] for r in records}):
        sel = [r for r in records if r["dataset"] == ds]
        hid = [r for r in layers if r["dataset"] == ds and r["layer_index"] < r["n_layers"] - 1]
        out = [r for r in layers if r["dataset"] == ds and r["layer_index"] == r["n_layers"] - 1]
        d = [100 * (r["W_to_K_b_to_minus_vth"]["macro_f1"] - r["trained"]["macro_f1"]) for r in sel]
        mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
        summary[ds] = {
            "trained_val_macro_f1": float(np.mean([100 * r["trained"]["macro_f1"] for r in sel])),
            "reverted_val_macro_f1": float(np.mean([100 * r["W_to_K_b_to_minus_vth"]["macro_f1"] for r in sel])),
            "revert_delta": float(np.mean(d)), "revert_delta_range": [float(min(d)), float(max(d))],
            **{f"hidden_{k}": mean(hid, k) for k in (
                "trained_anticausal_abs_share", "trained_diagonal_abs_share", "trained_non_toeplitz_var_share",
                "trained_recent_lag_share_causal", "trained_mean_row_sum", "delta_anticausal_abs_share",
                "delta_non_toeplitz_var_share", "relative_deviation", "corr_W_K", "mean_abs_bias_shift")},
            "hidden_relative_deviation_range": [min(r["relative_deviation"] for r in hid), max(r["relative_deviation"] for r in hid)],
            "hidden_corr_W_K_range": [min(r["corr_W_K"] for r in hid), max(r["corr_W_K"] for r in hid)],
            **{f"output_{k}": mean(out, k) for k in ("trained_anticausal_abs_share", "relative_deviation", "corr_W_K")}}
    # table bodies (per-layer operators, substitution rows) are written by make_tables.py from this file
    (EVIDENCE / "kernel_init_psn_operators.json").write_text(json.dumps(
        {"created_at": utc_now(), "split": "validation", "summary": summary, "records": records, "layers": layers}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
