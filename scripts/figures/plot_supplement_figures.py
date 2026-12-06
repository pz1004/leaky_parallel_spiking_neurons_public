#!/usr/bin/env python3
"""Draw the twelve figures of the Supplementary Material from stored aggregates.

Usage: plot_supplement_figures.py [--tables DIR] [--aggregates DIR] [--crossed FILE] [--hard-reset FILE]
                                  [--figures DIR] [--record FILE]

Nothing is trained or evaluated here; every plotted value is read from these files:

  <aggregates>/results_confusion_long.csv   confusion matrices
  <aggregates>/results_classwise.csv        HARDVS class recall
  <tables>/hardvs_recall_distribution.csv   HARDVS class-recall summary (checked against the class recalls)
  <tables>/native_temporal_scaling.csv      native-length sweep
  <tables>/matched_density_sparsity.csv     matched retraining
  <tables>/input_gradient_influence.csv     input-gradient influence
  <crossed>                                 corruptions, temporal shifts (results.csv of the crossed diagnostics)
  <hard-reset>                              hard-reset gap, VGG-Small A2 networks (written by hard_reset_gap.py)

Each figure is drawn at the width at which the Supplementary Material prints it (its \\textwidth is
498.66 pt), so text prints at 8 pt (labels) and 7 pt (ticks, legends), the sizes of the
article's own figures. Model colours and markers also follow the article: PSN purple
circles, A1 orange squares, A2 green diamonds.

The figures are written to --figures (default: FIGURES of scripts/common/paths.py). A record of inputs, outputs and
consistency checks goes to --record (default: evidence/supplement_figures.json); its paths are relative to the
repository when they lie inside it and absolute otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import AGGREGATES, EVIDENCE, FIGURES, MAIN_STUDY_TABLES  # noqa: E402
from experiments.release_paths import portable_path  # noqa: E402

# Output folder and input files by role; main() sets them from the command line.
OUT = FIGURES
SOURCES: dict[str, Path] = {}

TEXTWIDTH_IN = 498.66258 / 72.27
# Fraction of \textwidth given to each figure by its \includegraphics in the Supplementary Material.
PRINTED_FRACTION = {
    "cifar10_dvs_confusion.png": 0.92,
    "dvs_gesture_confusion.png": 0.92,
    "hardvs_recall_distribution.png": 0.92,
    "native_temporal_scaling.png": 0.86,
    "matched_density_sparsity_accuracy.png": 0.92,
    "matched_density_sparsity_macro_f1.png": 0.92,
    "cifar10_dvs_sensor_corruptions.png": 0.86,
    "dvs_gesture_sensor_corruptions.png": 0.86,
    "cifar10_dvs_temporal_diagnostics.png": 0.86,
    "dvs_gesture_temporal_diagnostics.png": 0.86,
    "input_gradient_influence.png": 0.62,
    "lpsn_hard_reset_bound.png": 0.86,
}

MODELS = ("psn", "lpsn_a1_lif_init", "lpsn_a2_soft")
LABEL = {"psn": "PSN", "lpsn_a1_lif_init": "A1", "lpsn_a2_soft": "A2"}
COLOR = {"psn": "#7570b3", "lpsn_a1_lif_init": "#d95f02", "lpsn_a2_soft": "#1b9e77"}
MARKER = {"psn": "o", "lpsn_a1_lif_init": "s", "lpsn_a2_soft": "D"}
DATASET = {"cifar10_dvs": "CIFAR10-DVS", "dvs_gesture": "DVS-Gesture"}
# Class index -> name. CIFAR10-DVS labels enumerate the sorted class directories
# (data.py, _scan_cifar); DVS-Gesture labels are the file stems of the tonic-format
# recordings, whose order is tonic.datasets.DVSGesture.classes.
CLASS_NAMES = {
    "cifar10_dvs": ["airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck"],
    "dvs_gesture": ["hand clapping", "right hand wave", "left hand wave",
                    "right arm cw", "right arm ccw", "left arm cw", "left arm ccw",
                    "arm roll", "air drums", "air guitar", "other gestures"],
}
CORRUPTIONS = (
    ("event_dropout", "Event dropout"),
    ("background_activity", "Background activity"),
    ("polarity_flip", "Polarity flip"),
    ("temporal_jitter", "Temporal jitter"),
    ("packet_loss", "Packet loss"),
    ("hot_pixels", "Hot pixels"),
)
DENSITY = (
    ("event_thin", "Event thinning", "Event retention"),
    ("event_thin_renorm", "Mass-renormalized thinning", "Event retention"),
    ("amplitude_scale", "Amplitude scaling", "Amplitude factor"),
    ("temporal_sparse", "Temporal sparsification", "Timestep retention"),
)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.1, "lines.markersize": 3.2,
    "grid.linewidth": 0.4, "grid.alpha": 0.35,
})

CHECKS: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    CHECKS.append(message)


def read(name: str) -> list[dict[str, str]]:
    with SOURCES[name].open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def figure(name: str, height_in: float, **kwargs):
    width = PRINTED_FRACTION[name] * TEXTWIDTH_IN
    return plt.subplots(figsize=(width, height_in), layout="constrained", **kwargs)


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=600)
    plt.close(fig)
    return path


def top_legend(fig, axis) -> None:
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False,
               handlelength=1.8, columnspacing=1.6)


def shared_limits(values: list[float], step: float = 10.0, pad: float = 2.0) -> tuple[float, float]:
    low = max(0.0, step * math.floor((min(values) - pad) / step))
    high = min(100.0, step * math.ceil((max(values) + pad) / step))
    return low, high


# ---------------------------------------------------------------- confusion matrices
def plot_confusion(dataset: str) -> Path:
    rows = [r for r in read("confusion") if r["experiment_id"] == "temporal_native"
            and r["dataset"] == dataset and r["time_steps"] == "32"]
    names = CLASS_NAMES[dataset]
    n = len(names)
    name = f"{dataset}_confusion.png"
    fig, axes = figure(name, 2.05 if dataset == "cifar10_dvs" else 2.1, ncols=3, sharey=True)
    for axis, model in zip(axes, MODELS):
        counts = np.zeros((n, n))
        stored = np.zeros((n, n))
        for r in rows:
            if r["model"] == model:
                counts[int(r["true_class"]), int(r["predicted_class"])] += int(r["count"])
                stored[int(r["true_class"]), int(r["predicted_class"])] = float(r["row_normalized_fraction"])
        fraction = counts / counts.sum(axis=1, keepdims=True)
        check(np.allclose(fraction, stored, atol=1e-12),
              f"{dataset} {LABEL[model]}: pooled counts reproduce the stored row-normalized fractions")
        image = axis.imshow(fraction, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(LABEL[model])
        # Names with their indices label the rows; the columns carry the same indices.
        axis.set_xticks(range(n), [str(k) for k in range(n)])
        axis.set_yticks(range(n), [f"{label} ({k})" for k, label in enumerate(names)])
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(True)
        axis.set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    fig.colorbar(image, ax=axes, shrink=0.75, aspect=25, pad=0.02, label="Fraction of true class")
    return save(fig, name)


# ---------------------------------------------------------------- HARDVS class recall
def plot_hardvs_recall() -> Path:
    # Masked PSN (mask width T, zero blending coefficient) reproduces PSN exactly and is not drawn.
    order = ("lif", "psn", "sliding_psn", "rpsu", "lpsn_a1_lif_init", "lpsn_a2_soft")
    names = {"lif": "LIF", "psn": "PSN*", "sliding_psn": "Sliding PSN",
             "rpsu": "RPSU", "lpsn_a1_lif_init": "A1*", "lpsn_a2_soft": "A2*"}
    rows = read("classwise")
    summary = {r["model_key"]: r for r in read("hardvs_summary")}
    values = []
    for model in order:
        recall = np.array([100 * float(r["recall"]) for r in rows if r["experiment_id"] == "hardvs_main"
                           and r["dataset"] == "hardvs" and r["model"] == model
                           and r["time_steps"] == "16" and r["condition"] == "clean"])
        check(recall.size == 300, f"HARDVS {model}: 300 class recalls")
        stored = summary[model]
        for key, value in (("recall_q1", np.percentile(recall, 25)), ("recall_median", np.median(recall)),
                           ("recall_q3", np.percentile(recall, 75)), ("recall_mean", recall.mean())):
            check(math.isclose(value, 100 * float(stored[key]), abs_tol=1e-9),
                  f"HARDVS {model}: {key} matches the stored class-recall summary")
        values.append(recall)
    name = "hardvs_recall_distribution.png"
    fig, axis = figure(name, 2.15)
    axis.boxplot(
        values, tick_labels=[names[m] for m in order], whis=1.5, widths=0.5,
        showmeans=True, showfliers=True, patch_artist=True,
        boxprops={"facecolor": "0.9", "edgecolor": "black", "linewidth": 0.7},
        whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7},
        medianprops={"color": "black", "linewidth": 1.2},
        meanprops={"marker": "^", "markerfacecolor": "white", "markeredgecolor": "black",
                   "markersize": 4, "markeredgewidth": 0.7},
        flierprops={"marker": "o", "markersize": 1.6, "markerfacecolor": "0.45",
                    "markeredgecolor": "none", "alpha": 0.6},
    )
    axis.set_ylabel("Class recall (%)")
    axis.set_ylim(-3, 103)
    axis.grid(axis="y")
    axis.tick_params(axis="x", length=0)
    return save(fig, name)


# ---------------------------------------------------------------- native lengths
def plot_native() -> Path:
    rows = read("native")
    name = "native_temporal_scaling.png"
    fig, axes = figure(name, 3.35, nrows=2, ncols=2, sharex=True, sharey="row")
    for column, dataset in enumerate(DATASET):
        for row_index, (metric, ylabel) in enumerate((("accuracy", "Accuracy (%)"), ("macro_f1", "Macro-F1 (%)"))):
            axis = axes[row_index, column]
            for model in MODELS:
                selected = sorted((r for r in rows if r["dataset_key"] == dataset and r["model_key"] == model),
                                  key=lambda r: int(r["time_steps"]))
                check(len(selected) == 4, f"native sweep {dataset} {LABEL[model]}: four lengths")
                x = [int(r["time_steps"]) for r in selected]
                axis.fill_between(x, [float(r[f"{metric}_ci_low_percent"]) for r in selected],
                                  [float(r[f"{metric}_ci_high_percent"]) for r in selected],
                                  color=COLOR[model], alpha=0.15, linewidth=0)
                axis.plot(x, [float(r[f"{metric}_percent"]) for r in selected], color=COLOR[model],
                          marker=MARKER[model], label=LABEL[model])
            axis.set_xscale("log", base=2)
            axis.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
            axis.minorticks_off()
            axis.grid(True)
            if row_index == 0:
                axis.set_title(DATASET[dataset])
            else:
                axis.set_xlabel("Timesteps $T$")
            if column == 0:
                axis.set_ylabel(ylabel)
    top_legend(fig, axes[0, 0])
    return save(fig, name)


# ---------------------------------------------------------------- matched retraining
def plot_density(metric: str, ylabel: str, name: str) -> Path:
    rows = [r for r in read("density") if r["dataset_key"] == "cifar10_dvs"]
    fig, axes = figure(name, 2.05, ncols=4, sharey=True)
    for axis, (condition, title, xlabel) in zip(axes, DENSITY):
        for model in MODELS:
            selected = sorted((r for r in rows if r["condition"] == condition and r["model_key"] == model),
                              key=lambda r: float(r["severity"]))
            check([float(r["severity"]) for r in selected] == [0.25, 0.5, 0.75, 1.0],
                  f"matched retraining {condition} {LABEL[model]}: levels 0.25 to 1")
            x = [float(r["severity"]) for r in selected]
            axis.fill_between(x, [float(r[f"{metric}_ci_low_percent"]) for r in selected],
                              [float(r[f"{metric}_ci_high_percent"]) for r in selected],
                              color=COLOR[model], alpha=0.15, linewidth=0)
            axis.plot(x, [float(r[f"{metric}_percent"]) for r in selected], color=COLOR[model],
                      marker=MARKER[model], label=LABEL[model])
        axis.axvline(1.0, color="0.5", linestyle="--", linewidth=0.7)
        axis.set_xticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1"])
        axis.set_xlim(0.18, 1.07)
        axis.grid(True)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    top_legend(fig, axes[0])
    return save(fig, name)


# ---------------------------------------------------------------- crossed post-training diagnostics
def crossed_rows(dataset: str) -> list[dict[str, str]]:
    return [r for r in read("crossed") if r["experiment_id"] == "temporal_native"
            and r["dataset"] == dataset and r["time_steps"] == "32"]


def point(rows, model: str, condition: str) -> list[tuple[float, float, float, float]]:
    selected = sorted((r for r in rows if r["model"] == model and r["condition"] == condition),
                      key=lambda r: float(r["severity"]))
    return [(float(r["severity"]), 100 * float(r["accuracy_mean"]), 100 * float(r["accuracy_ci_low"]),
             100 * float(r["accuracy_ci_high"])) for r in selected]


def draw_errorbars(axis, points, model: str, offset: float, line: bool = True) -> None:
    x = np.array([p[0] for p in points]) + offset
    y = np.array([p[1] for p in points])
    low = np.array([p[2] for p in points])
    high = np.array([p[3] for p in points])
    axis.errorbar(x, y, yerr=[y - low, high - y], color=COLOR[model], marker=MARKER[model],
                  linestyle="-" if line else "none", capsize=1.6, elinewidth=0.7, capthick=0.7,
                  label=LABEL[model])


def plot_corruptions(dataset: str) -> Path:
    rows = crossed_rows(dataset)
    name = f"{dataset}_sensor_corruptions.png"
    fig, axes = figure(name, 3.55, nrows=2, ncols=3, sharey=True)
    bounds: list[float] = []
    for axis, (condition, title) in zip(axes.flat, CORRUPTIONS):
        severities = sorted({float(r["severity"]) for r in rows if r["condition"] == condition})
        check(len(severities) == 3, f"{dataset} {condition}: three severities")
        for index, model in enumerate(MODELS):
            clean = point(rows, model, "clean")
            check(len(clean) == 1, f"{dataset} {LABEL[model]}: one clean T=32 row")
            measured = point(rows, model, condition)
            check([p[0] for p in measured] == severities, f"{dataset} {condition} {LABEL[model]}: all severities")
            # Severity levels sit at equally spaced positions; the tick labels give q.
            points = [(0.0,) + clean[0][1:]] + [(float(k + 1),) + p[1:] for k, p in enumerate(measured)]
            bounds += [p[2] for p in points] + [p[3] for p in points]
            draw_errorbars(axis, points, model, (index - 1) * 0.09)
        axis.set_xticks(range(4), ["0"] + [f"{s:g}" for s in severities])
        axis.set_xlim(-0.35, 3.35)
        axis.grid(True)
        axis.set_title(title)
        axis.set_xlabel("Severity $q$")
    low, high = shared_limits(bounds)
    for axis in axes[:, 0]:
        axis.set_ylabel("Accuracy (%)")
        axis.set_ylim(low, high)
    top_legend(fig, axes[0, 0])
    return save(fig, name)


def plot_temporal(dataset: str) -> Path:
    rows = crossed_rows(dataset)
    name = f"{dataset}_temporal_diagnostics.png"
    fig, axes = figure(name, 2.25, ncols=3, sharey=True)
    bounds: list[float] = []
    order = ("clean", "reverse", "permute")
    for index, model in enumerate(MODELS):
        points = []
        for position, condition in enumerate(order):
            found = point(rows, model, condition)
            check(len(found) == 1, f"{dataset} {LABEL[model]}: one {condition} row")
            points.append((float(position),) + found[0][1:])
        bounds += [p[2] for p in points] + [p[3] for p in points]
        draw_errorbars(axes[0], points, model, (index - 1) * 0.18, line=False)
        clean = points[0]
        for panel, condition in ((axes[1], "causal_prefix"), (axes[2], "temporal_sparse")):
            series = point(rows, model, condition)
            check([p[0] for p in series] == [0.25, 0.5, 0.75, 1.0], f"{dataset} {condition}: retention 0.25 to 1")
            check(series[-1][1:] == clean[1:], f"{dataset} {LABEL[model]} {condition}: retention 1 is the clean accuracy")
            bounds += [p[2] for p in series] + [p[3] for p in series]
            draw_errorbars(panel, series, model, (index - 1) * 0.018)
    axes[0].set_xticks(range(3), ["Clean", "Reversed", "Permuted"])
    axes[0].set_xlim(-0.55, 2.55)
    axes[0].set_title("Timestep order")
    axes[0].set_ylabel("Accuracy (%)")
    for panel, title, xlabel in ((axes[1], "Causal prefix", "Prefix retention"),
                                 (axes[2], "Temporal sparsification", "Timestep retention")):
        panel.set_xticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1"])
        panel.set_xlim(0.17, 1.08)
        panel.set_title(title)
        panel.set_xlabel(xlabel)
    for axis in axes:
        axis.grid(True)
    axes[0].set_ylim(*shared_limits(bounds))
    top_legend(fig, axes[1])
    return save(fig, name)


# ---------------------------------------------------------------- input-gradient influence
def plot_influence() -> Path:
    rows = read("influence")
    name = "input_gradient_influence.png"
    fig, axes = figure(name, 1.95, ncols=2, sharey=True)
    highest = 0.0
    for axis, dataset in zip(axes, DATASET):
        for model in MODELS:
            selected = sorted((r for r in rows if r["dataset_key"] == dataset and r["model_key"] == model),
                              key=lambda r: int(r["timestep"]))
            check(len(selected) == 32, f"influence {dataset} {LABEL[model]}: 32 timesteps")
            total = sum(float(r["normalized_influence_mean"]) for r in selected)
            check(abs(total - 1.0) < 1e-6, f"influence {dataset} {LABEL[model]}: normalized profile sums to one")
            t = [int(r["timestep"]) + 1 for r in selected]
            highest = max(highest, max(float(r["normalized_influence_ci_high"]) for r in selected))
            axis.fill_between(t, [float(r["normalized_influence_ci_low"]) for r in selected],
                              [float(r["normalized_influence_ci_high"]) for r in selected],
                              color=COLOR[model], alpha=0.18, linewidth=0)
            axis.plot(t, [float(r["normalized_influence_mean"]) for r in selected], color=COLOR[model],
                      label=LABEL[model])
        axis.set_xticks([1, 8, 16, 24, 32])
        axis.set_xlim(0, 33)
        axis.grid(True)
        axis.set_title(DATASET[dataset])
        axis.set_xlabel("Input timestep $t$")
    axes[0].set_ylim(0, 1.05 * highest)
    axes[0].set_ylabel("Normalized influence")
    top_legend(fig, axes[0])
    return save(fig, name)


# ---------------------------------------------------------------- hard-reset gap
def plot_hard_reset() -> Path:
    data = json.loads(SOURCES["hard_reset"].read_text(encoding="utf-8"))
    check(not data["problems"], "hard-reset gap: operator and closed-form gaps agree, all gaps are nonnegative, and "
                                "every selected checkpoint reproduces its recorded validation macro-F1")
    ticks = ["1", "2", "3", "4", "5", "FC", "Out"]
    series = (("cifar10_dvs", "selected", "black", "o", "-", -0.08),
              ("cifar10_dvs", "initial", "black", "o", ":", -0.08),
              ("dvs_gesture", "selected", "0.5", "s", "-", 0.08),
              ("dvs_gesture", "initial", "0.5", "s", ":", 0.08))
    name = "lpsn_hard_reset_bound.png"
    fig, axes = figure(name, 1.8, ncols=2)
    for axis, stat, title in ((axes[0], "mean_gap", "Mean gap $D[t]$"),
                              (axes[1], "mean_overshoot", "Mean overshoot at spikes")):
        for dataset, state, color, marker, style, offset in series:
            layers = data["summary"][f"{dataset}/{state}"]["by_layer"]
            runs = [r for r in data["runs"] if r["dataset"] == dataset and r["state"] == state]
            check(len(layers) == 7 and len(runs) == 5, f"hard-reset gap {dataset} {state}: seven layers, five seeds")
            for i, entry in enumerate(layers):
                values = [r["layers"][i][stat] for r in runs]
                check(abs(float(np.mean(values)) - entry[stat]["mean"]) < 1e-12
                      and min(values) == entry[stat]["min"] and max(values) == entry[stat]["max"],
                      f"hard-reset gap {dataset} {state} layer {i + 1} {stat}: summary matches the per-seed values")
            means = [entry[stat]["mean"] for entry in layers]
            lows = [entry[stat]["min"] for entry in layers]
            highs = [entry[stat]["max"] for entry in layers]
            axis.errorbar(np.arange(7) + offset, means, yerr=[np.subtract(means, lows), np.subtract(highs, means)],
                          color=color, marker=marker, linestyle=style, capsize=1.2, elinewidth=0.6,
                          markerfacecolor=color if state == "selected" else "white",
                          label=f"{DATASET[dataset]}, {state}")
        axis.set_xticks(range(7), ticks)
        axis.set_xlabel("LP-SN layer (Conv 1\u20135, FC, Out)")
        axis.set_title(title)
        axis.set_ylim(bottom=0)
        axis.grid(True)
    axes[0].set_ylabel("Membrane units ($V_{\\mathrm{th}}=1$)")
    axes[0].legend(frameon=False, loc="upper left")
    return save(fig, name)


def shown(path: Path) -> str:
    """Path relative to the repository when it lies inside it, else the absolute path."""
    return portable_path(path.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the twelve figures of the Supplementary Material from stored "
                                                 "aggregates and write a record of inputs, outputs and checks.")
    parser.add_argument("--aggregates", type=Path, default=AGGREGATES,
                        help="folder with results_confusion_long.csv and results_classwise.csv "
                             "(default: AGGREGATES of scripts/common/paths.py, LPSN_AGGREGATES)")
    parser.add_argument("--tables", type=Path, default=MAIN_STUDY_TABLES,
                        help="folder with hardvs_recall_distribution.csv, native_temporal_scaling.csv, "
                             "matched_density_sparsity.csv and input_gradient_influence.csv "
                             "(default: MAIN_STUDY_TABLES of scripts/common/paths.py)")
    parser.add_argument("--crossed", type=Path, default=AGGREGATES / "results.csv",
                        help="results.csv of the crossed post-training diagnostics: sensor corruptions and temporal "
                             "shifts (default: results.csv in AGGREGATES)")
    parser.add_argument("--hard-reset", type=Path, default=EVIDENCE / "hard_reset_gap.json",
                        help="record written by hard_reset_gap.py (default: evidence/hard_reset_gap.json)")
    parser.add_argument("--figures", type=Path, default=FIGURES,
                        help="output folder for the twelve figures (default: FIGURES of scripts/common/paths.py)")
    parser.add_argument("--record", type=Path, default=EVIDENCE / "supplement_figures.json",
                        help="output record of inputs, outputs and checks (default: evidence/supplement_figures.json)")
    return parser.parse_args()


def main() -> int:
    global OUT
    args = parse_args()
    OUT = args.figures
    SOURCES.update({
        "confusion": args.aggregates / "results_confusion_long.csv",
        "classwise": args.aggregates / "results_classwise.csv",
        "hardvs_summary": args.tables / "hardvs_recall_distribution.csv",
        "native": args.tables / "native_temporal_scaling.csv",
        "density": args.tables / "matched_density_sparsity.csv",
        "crossed": args.crossed,
        "influence": args.tables / "input_gradient_influence.csv",
        "hard_reset": args.hard_reset,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_confusion("cifar10_dvs"),
        plot_confusion("dvs_gesture"),
        plot_hardvs_recall(),
        plot_native(),
        plot_density("accuracy", "Test accuracy (%)", "matched_density_sparsity_accuracy.png"),
        plot_density("macro_f1", "Test macro-F1 (%)", "matched_density_sparsity_macro_f1.png"),
        plot_corruptions("cifar10_dvs"),
        plot_corruptions("dvs_gesture"),
        plot_temporal("cifar10_dvs"),
        plot_temporal("dvs_gesture"),
        plot_influence(),
        plot_hard_reset(),
    ]
    record = {
        "inputs": {shown(path): sha256(path) for path in SOURCES.values()},
        "outputs": {shown(path): sha256(path) for path in outputs},
        "printed_width_in": {name: round(fraction * TEXTWIDTH_IN, 4) for name, fraction in PRINTED_FRACTION.items()},
        "checks": CHECKS,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(outputs)} figures to {shown(OUT)}; {len(CHECKS)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
