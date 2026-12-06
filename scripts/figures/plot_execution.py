"""Figure and LaTeX tables from the idle-GPU measurement window (latest evidence/measurement/<stamp>/summary.json)
and the profiler counts (evidence/profile_counts.json).

Writes:
  figures/execution_vs_T.png                         VGG-Small, T in {8,16,32,64}, B in {1,16}
  evidence/tex/execution_main.tex                     VGG-Small T=32 rows (main-text table)
  evidence/tex/execution_arch.tex                     T=32 rows by architecture (main-text table)
  evidence/tex/execution_supp.tex                     all 84 cells, median [IQR] (supplement)
  evidence/tex/profile_supp.tex                       kernel launches and counted FLOPs (supplement)
  evidence/tex/equality_supp.tex                      functional checks of the re-implementations (supplement)
  evidence/execution_summary_flat.json                medians and derived ratios used in the text
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FIGURES  # noqa: E402

LABEL = {"psn": "PSN", "a1_dense": "A1, kernel rebuilt per call", "a1_cached": "A1, cached kernel",
         "lif_no_reset": "Recurrent LIF, no reset", "a2_matrix": "A2, matrix correction", "a2_retained": "A2, retained correction",
         "lif_soft_detached": "Recurrent LIF, detached soft reset", "diagonal_dense": "Diagonal, dense",
         "diagonal_elementwise": "Diagonal, elementwise"}
SHORT = {"psn": "PSN", "a1_dense": "A1 (rebuilt)", "a1_cached": "A1 (cached)", "lif_no_reset": "LIF, no reset",
         "a2_matrix": "A2 (matrix)", "a2_retained": "A2 (retained)", "lif_soft_detached": "LIF, soft reset",
         "diagonal_dense": "Diagonal (dense)", "diagonal_elementwise": "Diagonal (elementwise)"}
ARCH = {"vgg_small": "VGG-Small", "vgg_small_half": "Half-width VGG", "spiking_resnet18": "ResNet-18"}
ARCH_SHORT = {"vgg_small": "VGG", "vgg_small_half": "Half VGG", "spiking_resnet18": "ResNet-18"}
ORDER = ["psn", "a1_dense", "a1_cached", "lif_no_reset", "a2_matrix", "a2_retained", "lif_soft_detached",
         "diagonal_dense", "diagonal_elementwise"]
KEYS = ("latency_ms", "throughput_samples_s", "joules_per_inference", "joules_per_sample", "net_joules_per_sample",
        "peak_allocated_mib", "forward_loss_ms", "backward_ms", "optimizer_reset_ms", "total_step_ms", "step_peak_allocated_mib")
TS = (8, 16, 32, 64)


def latest() -> Path:
    runs = sorted(p for p in (EVIDENCE / "measurement").glob("*/summary.json"))
    if not runs:
        raise FileNotFoundError("no measurement summary")
    return runs[-1]


def med(entry, key):
    v = entry.get(key)
    return v["median"] if isinstance(v, dict) else None


def iqr(entry, key):
    v = entry.get(key)
    return (v["q1"], v["q3"]) if isinstance(v, dict) else (None, None)


def f(v, d):
    return "--" if v is None else f"{v:.{d}f}"


def main() -> None:
    path = latest()
    data = json.loads(path.read_text())
    prof = {(r["architecture"], r["T"], r["implementation"]): r for r in json.loads((EVIDENCE / "profile_counts.json").read_text())["rows"]}
    flat, cells = {}, {}
    for c in data["cells"]:
        k = f"{c['architecture']}/T{c['T']}/{c['implementation']}/B{c['batch']}"
        cells[k] = c
        flat[k] = {key: med(c, key) for key in KEYS}
        p = prof.get((c["architecture"], c["T"], c["implementation"]))
        if p:
            flat[k]["launches_inference"] = p["inference"]["cuda_launch_calls"]
            flat[k]["launches_training_step"] = p["training_step"]["cuda_launch_calls"]
            flat[k]["counted_gflops_inference_b16"] = p["inference"]["counted_flops"] / 1e9
    # derived ratios used in the text (relative to PSN in the same architecture, T and batch)
    ratios = {}
    for k, e in flat.items():
        arch, t, impl, b = k.split("/")
        ref = flat.get(f"{arch}/{t}/psn/{b}")
        if ref and impl != "psn":
            ratios[k] = {f"{key}_vs_psn": e[key] / ref[key] for key in ("latency_ms", "joules_per_sample", "total_step_ms", "peak_allocated_mib")
                         if e[key] and ref[key]}
    for k in list(flat):
        arch, t, impl, b = k.split("/")
        if impl == "a2_matrix" and f"{arch}/{t}/lif_soft_detached/{b}" in flat:
            ref = flat[f"{arch}/{t}/lif_soft_detached/{b}"]
            ratios.setdefault(k, {}).update({"latency_vs_lif_soft": flat[k]["latency_ms"] / ref["latency_ms"],
                                            "total_step_vs_lif_soft": flat[k]["total_step_ms"] / ref["total_step_ms"],
                                            "backward_vs_lif_soft": flat[k]["backward_ms"] / ref["backward_ms"],
                                            "forward_loss_vs_lif_soft": flat[k]["forward_loss_ms"] / ref["forward_loss_ms"],
                                            "energy_vs_lif_soft": flat[k]["joules_per_sample"] / ref["joules_per_sample"]})
        if impl == "a1_dense" and f"{arch}/{t}/lif_no_reset/{b}" in flat:
            ref = flat[f"{arch}/{t}/lif_no_reset/{b}"]
            ratios.setdefault(k, {}).update({"latency_vs_lif_no_reset": flat[k]["latency_ms"] / ref["latency_ms"],
                                            "total_step_vs_lif_no_reset": flat[k]["total_step_ms"] / ref["total_step_ms"],
                                            "energy_vs_lif_no_reset": flat[k]["joules_per_sample"] / ref["joules_per_sample"]})
    (EVIDENCE / "execution_summary_flat.json").write_text(json.dumps({"source": str(path), "idle_power_w_start": data["idle_power_w_start"],
                                                                      "cells": flat, "ratios": ratios}, indent=1))
    tex = EVIDENCE / "tex"
    tex.mkdir(exist_ok=True)

    # main table: VGG-Small, T=32
    rows = []
    for impl in ORDER:
        e1, e16 = flat[f"vgg_small/T32/{impl}/B1"], flat[f"vgg_small/T32/{impl}/B16"]
        rows.append(" & ".join([SHORT[impl], f"{e16['launches_inference']}/{e16['launches_training_step']}",
                                f(e1["latency_ms"], 2), f(e1["joules_per_sample"], 3),
                                f(e16["latency_ms"], 1), f(e16["throughput_samples_s"], 0), f(e16["joules_per_inference"], 2),
                                f(e16["joules_per_sample"], 3), f(e16["peak_allocated_mib"], 0),
                                f(e16["forward_loss_ms"], 1), f(e16["backward_ms"], 1), f(e16["total_step_ms"], 1),
                                f(e16["step_peak_allocated_mib"], 0)]) + r"\\")
    (tex / "execution_main.tex").write_text("\n".join(rows) + "\n")

    # architecture table: T=32, PSN/A1/A2
    rows = []
    for arch in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
        for impl in ("psn", "a1_dense", "a2_matrix"):
            e1, e16 = flat[f"{arch}/T32/{impl}/B1"], flat[f"{arch}/T32/{impl}/B16"]
            rows.append(" & ".join([ARCH_SHORT[arch] if impl == "psn" else "", {"psn": "PSN", "a1_dense": "A1", "a2_matrix": "A2"}[impl],
                                    f"{e16['launches_inference']}", f(e1["latency_ms"], 2), f(e1["joules_per_sample"], 3),
                                    f(e16["latency_ms"], 1), f(e16["joules_per_inference"], 2), f(e16["joules_per_sample"], 3),
                                    f(e16["total_step_ms"], 1)]) + r"\\")
        rows.append(r"\addlinespace")
    (tex / "execution_arch.tex").write_text("\n".join(rows[:-1]) + "\n")

    # supplement: every cell, inference (median [IQR]) and training step
    rows, steps = [], []
    for c in data["cells"]:
        k = f"{c['architecture']}/T{c['T']}/{c['implementation']}/B{c['batch']}"
        e = flat[k]

        def mi(key, d):
            lo, hi = iqr(c, key)
            return "--" if e[key] is None else f"{e[key]:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
        head = [ARCH[c["architecture"]], str(c["T"]), SHORT[c["implementation"]], str(c["batch"])]
        rows.append(" & ".join(head + [mi("latency_ms", 2), f(e["throughput_samples_s"], 0), mi("joules_per_sample", 3),
                                       f(e["joules_per_inference"], 3), f(e["net_joules_per_sample"], 3), f(e["peak_allocated_mib"], 0)]) + r"\\")
        steps.append(" & ".join(head + [f(e["forward_loss_ms"], 2), f(e["backward_ms"], 2), f(e["optimizer_reset_ms"], 2),
                                        f(e["total_step_ms"], 2), f(e["step_peak_allocated_mib"], 0)]) + r"\\")
    (tex / "execution_supp.tex").write_text("\n".join(rows) + "\n")
    (tex / "execution_steps_supp.tex").write_text("\n".join(steps) + "\n")

    # supplement: profiler counts
    rows = []
    for (arch, t, impl), p in prof.items():
        rows.append(" & ".join([ARCH[arch], str(t), SHORT[impl], str(p["inference"]["cuda_launch_calls"]), str(p["inference"]["aten_ops"]),
                                f"{p['inference']['counted_flops'] / 1e9:.1f}", str(p["training_step"]["cuda_launch_calls"]),
                                str(p["training_step"]["aten_ops"]), f"{p['training_step']['counted_flops'] / 1e9:.1f}"]) + r"\\")
    (tex / "profile_supp.tex").write_text("\n".join(rows) + "\n")

    # supplement: functional equality checks of the timed re-implementations
    checks = json.loads((path.parent / "equality_checks.json").read_text())
    rows = []
    for ch in checks:
        g = "exact" if ch["input_gradient_equal"] else f"{ch['input_gradient_rel_l2']:.1e}"
        rows.append(" & ".join([SHORT[ch["implementation"]], SHORT[ch["reference"]], str(ch["T"]),
                                "yes" if ch["outputs_equal"] else "no", g]) + r"\\")
    (tex / "equality_supp.tex").write_text("\n".join(rows) + "\n")
    eq_summary = {"checks": len(checks), "outputs_equal": sum(ch["outputs_equal"] for ch in checks),
                  "output_mismatch_cases": [(ch["reference"], ch["implementation"], ch["T"]) for ch in checks if not ch["outputs_equal"]],
                  "max_rel_grad_when_outputs_equal": max(ch["input_gradient_rel_l2"] for ch in checks if ch["outputs_equal"]),
                  "rel_grad_range_when_outputs_differ": [min((ch["input_gradient_rel_l2"] for ch in checks if not ch["outputs_equal"]), default=None),
                                                         max((ch["input_gradient_rel_l2"] for ch in checks if not ch["outputs_equal"]), default=None)]}
    (EVIDENCE / "execution_equality_summary.json").write_text(json.dumps(eq_summary, indent=1))

    draw_figure(flat, (FIGURES / "execution_vs_T.png",))
    print("figure and tables from", path)


def draw_figure(flat, outputs) -> None:
    """VGG-Small across T at both batch sizes. Legend names are the row names of the article's execution table (SHORT);
    PSN is drawn last with open markers because it nearly coincides with the A1 curves. Drawn at its printed width in the
    article (0.92 of the text width, 6.43 in), so that the 7-8 pt text prints at that size; log y axes carry 1-2-5 labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
    style = {"a1_dense": ("#d95f02", "s", "-"), "a1_cached": ("#d95f02", "s", "--"),
             "lif_no_reset": ("#e6ab02", "^", ":"), "a2_matrix": ("#1b9e77", "D", "-"), "a2_retained": ("#1b9e77", "D", "--"),
             "lif_soft_detached": ("#66a61e", "v", ":"), "diagonal_elementwise": ("#666666", "x", "-."),
             "psn": ("#7570b3", "o", "-")}
    fig, axes = plt.subplots(2, 3, figsize=(6.43, 4.13), layout="constrained")
    panels = (("latency_ms", "Inference latency (ms/batch)"), ("joules_per_sample", "Gross energy (J/sample)"),
              ("total_step_ms", "Training step (ms)"))
    for row, b in enumerate((1, 16)):
        for col, (key, ylabel) in enumerate(panels):
            ax = axes[row, col]
            for impl, (color, marker, ls) in style.items():
                ys = [flat[f"vgg_small/T{T}/{impl}/B{b}"][key] for T in TS]
                psn = impl == "psn"
                ax.plot(TS, ys, color=color, marker=marker, linestyle=ls, markersize=3.6 if psn else 3.2, linewidth=1.1,
                        markerfacecolor="white" if psn else color, zorder=5 if psn else 2, label=SHORT[impl])
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xticks(TS); ax.set_xticklabels([str(t) for t in TS]); ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("$T$"); ax.set_ylabel(ylabel)
            ax.set_title(f"({'abcdef'[3 * row + col]}) batch {b}", loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(SHORT[k]) for k in ORDER if SHORT[k] in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncol=4, frameon=False)
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=600)


def figure_only() -> None:
    """Redraw the figure from the stored medians (evidence/execution_summary_flat.json); no evidence file or table
    is written."""
    flat = json.loads((EVIDENCE / "execution_summary_flat.json").read_text())["cells"]
    draw_figure(flat, (FIGURES / "execution_vs_T.png",))
    print("figure redrawn from evidence/execution_summary_flat.json")


if __name__ == "__main__":
    figure_only() if "--figure-only" in sys.argv else main()
