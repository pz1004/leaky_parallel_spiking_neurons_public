"""Constant-input steady state of A1 (no reset) and A2 (soft reset) with the evaluated constants (CPU).

g = alpha = 1/tau = 1/2, lambda = 1/2, V_th = 1. For constant input x: asymptotic firing rate r(x),
mean surrogate derivative E[sigma(H - V_th)] with the ATan(alpha=2) surrogate sigma(u) = 1/(1 + (pi u)^2),
and the bounds of the proposition. Writes evidence/rate_transfer.json and figures/reset_rate_transfer.png.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FIGURES  # noqa: E402

LAM, G, VTH = 0.5, 0.5, 1.0
BURN, STEPS = 200, 4000


def simulate(x: float, reset: bool, exact: bool = False):
    # exact=True runs the recurrence in rational arithmetic. It is used at the boundary inputs x = V_th and x = V_th/g,
    # where float64 rounds the reset-free membrane 1 - 2^-t up to V_th at t = 54 and would register spurious spikes.
    lam, g, vth = (Fraction(1, 2), Fraction(1, 2), Fraction(1)) if exact else (LAM, G, VTH)
    xx = Fraction(x) if exact else x
    v = lam * 0
    spikes, sig, h_rel = [], [], []
    for t in range(BURN + STEPS):
        h = lam * v + g * xx
        s = 1 if h >= vth else 0  # an int, so that v stays rational in exact mode
        v = h - vth * s if reset else h
        if t >= BURN:
            rel = float(h - vth)
            spikes.append(float(s)); sig.append(1.0 / (1.0 + (math.pi * rel) ** 2)); h_rel.append(rel)
    return float(np.mean(spikes)), float(np.mean(sig)), float(np.min(h_rel)), float(np.max(h_rel))


def main() -> None:
    xs = np.round(np.linspace(0.0, 3.0, 601), 6)
    rows = []
    for x in xs:
        exact = bool(np.isclose(x, VTH) or np.isclose(x, VTH / G))
        r1, s1, lo1, hi1 = simulate(float(x), False, exact)
        r2, s2, lo2, hi2 = simulate(float(x), True, exact)
        # Proposition 3(b): r = 0 for x <= V_th, r = 1 for x >= V_th/g, and the two bounds in between.
        if x <= VTH:
            lower = upper = 0.0
        elif x >= VTH / G:
            lower = upper = 1.0
        else:
            lower, upper = G * (x - VTH) / VTH, G * x / VTH
        rows.append({"x": float(x), "a1_rate": r1, "a2_rate": r2, "a1_mean_surrogate": s1, "a2_mean_surrogate": s2,
                     "a1_margin_range": [lo1, hi1], "a2_margin_range": [lo2, hi2],
                     "a2_rate_lower_bound": lower, "a2_rate_upper_bound": upper,
                     "a2_within_bounds": bool(lower - 1e-9 <= r2 <= upper + 1e-9)})
    distinct_a1 = sorted({round(r["a1_rate"], 6) for r in rows})
    distinct_a2 = sorted({round(r["a2_rate"], 4) for r in rows})
    summary = {"constants": {"lambda": LAM, "g": G, "V_th": VTH}, "a1_distinct_rates": distinct_a1,
               "a2_distinct_rate_levels": len(distinct_a2), "a2_all_within_bounds": all(r["a2_within_bounds"] for r in rows),
               "examples": {str(x): next((r["a2_rate"], r["a1_rate"]) for r in rows if abs(r["x"] - x) < 1e-9) for x in (1.05, 1.2, 1.5, 2.0, 2.5)},
               "a1_surrogate_at_x3": next(r["a1_mean_surrogate"] for r in rows if abs(r["x"] - 3.0) < 1e-9),
               "a2_surrogate_at_x3": next(r["a2_mean_surrogate"] for r in rows if abs(r["x"] - 3.0) < 1e-9),
               "a2_margin_range_1_to_2": [min(r["a2_margin_range"][0] for r in rows if 1.0 < r["x"] < 2.0),
                                          max(r["a2_margin_range"][1] for r in rows if 1.0 < r["x"] < 2.0)]}
    (EVIDENCE / "rate_transfer.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Drawn at the printed column width (3.45 in) with the article's type sizes (8 pt labels, 7 pt ticks and legend).
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), layout="constrained")
    x = [r["x"] for r in rows]
    # Shaded only where Proposition 3(b) gives bounds (V_th < x < V_th/g); outside it the rate itself is fixed.
    axes[0].fill_between(x, [r["a2_rate_lower_bound"] for r in rows], [r["a2_rate_upper_bound"] for r in rows],
                         where=[VTH < xi < VTH / G for xi in x], color="#1b9e77", alpha=0.15, linewidth=0,
                         label="A2 rate bounds")
    axes[0].plot(x, [r["a1_rate"] for r in rows], color="#d95f02", linewidth=1.2, label="A1 (no reset)")
    axes[0].plot(x, [r["a2_rate"] for r in rows], color="#1b9e77", linewidth=1.0, label="A2 (soft reset)")
    axes[0].set_xlabel("Constant input $x$"); axes[0].set_ylabel("Steady-state firing rate")
    axes[1].plot(x, [r["a1_mean_surrogate"] for r in rows], color="#d95f02", linewidth=1.2, label="A1 (no reset)")
    axes[1].plot(x, [r["a2_mean_surrogate"] for r in rows], color="#1b9e77", linewidth=1.0, label="A2 (soft reset)")
    axes[1].set_xlabel("Constant input $x$"); axes[1].set_ylabel("Mean surrogate factor")
    for axis in axes:
        axis.set_xticks([0, 1, 2, 3])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0)
    for path in (FIGURES / "reset_rate_transfer.png",):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600)
    print("saved figure")


if __name__ == "__main__":
    main()
