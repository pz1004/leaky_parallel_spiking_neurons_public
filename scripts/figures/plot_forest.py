"""Forest plot of paired macro-F1 differences against PSN across every evaluated setting (CPU).

Sources: evidence/statistics_native.json (VGG-Small native lengths, HARDVS),
evidence/statistics_architecture_families.json (half-VGG, ResNet-18 at T=32), evidence/analysis_replication.json (seven
replication seeds at T=32) and evidence/analysis_dvs_lip_hardvs30.json (DVS-Lip at T=32, HARDVS-30 at T=16). Intervals
are the paper's seed-bootstrap 95% intervals (five or seven paired seeds, evaluation examples fixed).
Writes figures/forest_macro_f1.png and evidence/forest_data.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FIGURES  # noqa: E402

NAMES = {"cifar10_dvs": "CIFAR10-DVS", "dvs_gesture": "DVS-Gesture", "hardvs": "HARDVS", "dvs_lip": "DVS-Lip"}


def seven_seed(name: str, family: str, dataset: str, prefix: str) -> dict:
    """Seven-seed contrasts against PSN from an analyze_studies.py output, keyed by model."""
    fam = json.loads((EVIDENCE / name).read_text())["families"][family]
    return {c["left"].removeprefix(prefix).upper(): c["macro_f1"] for c in fam
            if c["dataset"] == dataset and c["right"] == prefix + "psn"}


def main() -> None:
    native = json.loads((EVIDENCE / "statistics_native.json").read_text())["rows"]
    arch_rows = json.loads((EVIDENCE / "statistics_architecture_families.json").read_text())["rows"]
    rows = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for T in (8, 16, 32, 64):
            for model in ("A1", "A2"):
                r = next(x for x in native if x["dataset"] == ds and x["T"] == T and x["model"] == model)
                rows.append({"group": NAMES[ds], "label": f"VGG-Small, T={T}", "model": model,
                             "delta": r["macro_f1_delta"], "ci": r["macro_f1_delta_seed_ci"]})
        for arch, label in (("vgg_small_half", "Half-width VGG, T=32"), ("spiking_resnet18", "ResNet-18, T=32")):
            for left, model in (("lpsn_a1_lif_init", "A1"), ("lpsn_a2_soft", "A2")):
                r = next(x for x in arch_rows if x["dataset"] == ds and x["architecture"] == arch and x["left"] == left and x["right"] == "psn")
                rows.append({"group": NAMES[ds], "label": label, "model": model, "delta": r["macro_f1_delta"], "ci": r["macro_f1_seed_ci"]})
        rep = seven_seed("analysis_replication.json", "replication_macro_f1", ds, "rep_")
        for model in ("A1", "A2"):
            rows.append({"group": NAMES[ds], "label": "Replication, T=32", "model": model, "delta": rep[model]["delta"],
                         "ci": rep[model]["seed_ci"], "seeds": 7})
    lip = seven_seed("analysis_dvs_lip_hardvs30.json", "dvs_lip_macro_f1", "dvs_lip", "")
    for model in ("A1", "A2"):
        rows.append({"group": "DVS-Lip", "label": "VGG-Small, T=32", "model": model, "delta": lip[model]["delta"], "ci": lip[model]["seed_ci"],
                     "seeds": 7})
    for model in ("A1", "A2"):
        r = next(x for x in native if x["dataset"] == "hardvs" and x["model"] == model)
        rows.append({"group": "HARDVS", "label": "VGG-Small, T=16", "model": model, "delta": r["macro_f1_delta"], "ci": r["macro_f1_delta_seed_ci"]})
    sub = seven_seed("analysis_dvs_lip_hardvs30.json", "hardvs30_macro_f1", "hardvs30", "")
    for model in ("A1", "A2"):
        rows.append({"group": "HARDVS", "label": "30 classes, T=16", "model": model, "delta": sub[model]["delta"], "ci": sub[model]["seed_ci"],
                     "seeds": 7})
    (EVIDENCE / "forest_data.json").write_text(json.dumps(rows, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    short = {"VGG-Small, T=8": "VGG, $T=8$", "VGG-Small, T=16": "VGG, $T=16$", "VGG-Small, T=32": "VGG, $T=32$",
             "VGG-Small, T=64": "VGG, $T=64$", "Half-width VGG, T=32": "Half-width VGG, $T=32$",
             "ResNet-18, T=32": "ResNet-18, $T=32$", "Replication, T=32": "VGG, $T=32$, replication",
             "30 classes, T=16": "VGG, $T=16$, HARDVS-30"}
    settings = []
    for r in rows:
        key = (r["group"], r["label"])
        if key not in settings:
            settings.append(key)
    fig, ax = plt.subplots(figsize=(3.45, 5.3), layout="constrained")
    # Squares for A1 and diamonds for A2, as in every other data figure.
    colors = {"A1": "#d95f02", "A2": "#1b9e77"}
    offsets = {"A1": -0.18, "A2": 0.18}
    ypos, headers = {}, {}
    y, previous = 0.0, None
    for key in settings:
        if key[0] != previous:
            if previous is not None:
                y += 0.4
            headers[key[0]] = y
            y += 0.9
        ypos[key] = y
        y += 1.0
        previous = key[0]
    for r in rows:
        yy = ypos[(r["group"], r["label"])] + offsets[r["model"]]
        ax.errorbar(r["delta"], yy, xerr=[[r["delta"] - r["ci"][0]], [r["ci"][1] - r["delta"]]], fmt={"A1": "s", "A2": "D"}[r["model"]],
                    color=colors[r["model"]], markersize=2.8, elinewidth=0.9, capsize=0, label=f"{r['model']} minus PSN")
    ax.axvline(0, color="0.4", linewidth=0.7, linestyle="--")
    ax.set_yticks([ypos[k] for k in settings])
    ax.set_yticklabels([short[k[1]] for k in settings])
    for group, yy in headers.items():
        ax.text(-0.02, yy, group, transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold")
    ax.set_ylim(y - 0.4, -0.6)
    # The legend names the contrast (A1 or A2 minus PSN).
    ax.set_xlabel("Macro-F1 difference (points)")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="outside lower center", ncol=2, frameon=False)
    for path in (FIGURES / "forest_macro_f1.png",):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600)
    print(len(rows), "effects plotted")


if __name__ == "__main__":
    main()
