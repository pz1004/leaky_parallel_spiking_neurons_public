"""Tables and derived values for the seven-seed replication, the gain-matched diagonal and PSN learning-rate controls,
DVS-Lip, the 30-class HARDVS subset, and the inference-time reset switch across backbones (CPU).

Numbers are never typed by hand. Sources: evidence/analysis_<study>.json (analyze_studies.py), the run directories listed in
the frozen protocols (train_result.json, metrics.jsonl, per-sample test records), the split manifests,
evidence/analysis_controls.json (the control conditions of analyze_controls.py, unchanged), and
evidence/reset_switch_backbones/{validation,test}/.
Writes evidence/study_tables.json (every derived value) and evidence/tex/<name>.tex (table bodies used in the paper or its
supplement).

Timestamp units: DVS-Lip and HARDVS store microseconds (a DVS-Lip word recording spans about 1.2 s; checked on raw files).
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, HARDVS_MAIN  # noqa: E402
from scripts.common.stats_lib import (clean_record, exact_signed_rank, holm, paired_t, per_sample,  # noqa: E402
                                      predictions, seed_ci)

TEX = EVIDENCE / "tex"
NAMES = {"cifar10_dvs": "CIFAR10-DVS", "dvs_gesture": "DVS-Gesture", "dvs_lip": "DVS-Lip", "hardvs30": "HARDVS-30"}
CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11, "dvs_lip": 100, "hardvs30": 30}
UNIT_TO_MS = {"dvs_lip": 1e-3, "hardvs30": 1e-3}
MODEL = {"psn": "PSN", "a1": "A1", "a2": "A2", "rep_psn": "PSN", "rep_a1": "A1", "rep_a2": "A2"}
TRAIN_EPOCH = 20


def load(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())


def index(protocol: dict) -> dict:
    out = {(r["condition"], r["dataset"], r["seed"]): Path(r["run_dir"]) for r in protocol["runs"]}
    for r in protocol.get("reused_runs", protocol.get("five_seed_runs", [])):
        out.setdefault((r["name"], r["dataset"], r["seed"]), Path(r["run_dir"]))
    return out


def run_detail(run_dir: Path) -> dict:
    rows = sorted((json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()), key=lambda r: r["epoch"])
    if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
        raise RuntimeError(f"{run_dir}: epochs are not 1..{len(rows)}")
    result = json.loads((run_dir / "train_result.json").read_text())
    sel = rows[result["best_epoch"] - 1]
    rec = clean_record(run_dir)
    return {"selected_epoch": result["best_epoch"], "executed_epochs": result["executed_epochs"],
            "validation_macro_f1": 100 * result["best_validation_value"], "validation_accuracy": 100 * sel["validation"]["accuracy"],
            "train_accuracy_at_selected": 100 * sel["train"]["accuracy"],
            "train_accuracy_epoch_20": 100 * rows[TRAIN_EPOCH - 1]["train"]["accuracy"] if len(rows) >= TRAIN_EPOCH else None,
            "test_macro_f1": 100 * rec["macro_f1"], "test_accuracy": 100 * rec["accuracy"]}


def recall_profile(dirs: list[Path], k: int) -> dict:
    labels, preds, _ = predictions(dirs)
    med, zero, top = [], [], []
    for p in preds:
        rec = [float(np.mean(p[labels == c] == c)) for c in range(k)]
        med.append(100 * float(np.median(rec)))
        zero.append(sum(r == 0 for r in rec))
        top.append(100 * max(Counter(p.tolist()).values()) / len(labels))
    sizes = Counter(labels.tolist())
    return {"median_class_recall": float(np.mean(med)), "seed_median_class_recall": med,
            "zero_recall_classes": float(np.mean(zero)), "seed_zero_recall_classes": zero,
            "largest_predicted_class_share": float(np.mean(top)),
            "test_class_size_min": min(sizes.values()), "test_class_size_max": max(sizes.values())}


def f2(x: float) -> str:
    return f"{x:.2f}"


def sd(x: float) -> str:
    return f"${x:+.2f}$"


def ci(c) -> str:
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def uci(c) -> str:
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def p_cell(p: float) -> str:
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


# ----------------------------------------------------------------------------------------------- seven-seed studies
def seven_seed(values: dict, tex: dict) -> None:
    rep, lip = load("analysis_replication.json"), load("analysis_dvs_lip_hardvs30.json")
    prot = {"replication": load("protocol_replication.json"), "dvs_lip_hardvs30": load("protocol_dvs_lip_hardvs30.json")}
    idx = {s: index(p) for s, p in prot.items()}
    blocks = [("replication", rep, "replication_macro_f1", "cifar10_dvs"), ("replication", rep, "replication_macro_f1", "dvs_gesture"),
              ("dvs_lip_hardvs30", lip, "dvs_lip_macro_f1", "dvs_lip"), ("dvs_lip_hardvs30", lip, "hardvs30_macro_f1", "hardvs30")]
    main, stats = [], []
    for study, analysis, fam, ds in blocks:
        seeds = prot[study]["seeds"]
        cons = [c for c in analysis["families"][fam] if c["dataset"] == ds]
        sided = "one" if analysis["primary_tests"][fam][1] == "greater" else "two"
        for c in sorted(cons, key=lambda c: c["left"]):
            m, a = c["macro_f1"], c["accuracy"]
            left = analysis["conditions"][f"{ds}/{c['left']}"]
            right = analysis["conditions"][f"{ds}/{c['right']}"]
            exact = m["exact_p_greater"] if sided == "one" else m["exact_p_two_sided"]
            key = f"{study}/{ds}/{MODEL[c['left']]}-{MODEL[c['right']]}"
            values[key] = {"psn_macro_f1": right["macro_f1"], "model_macro_f1": left["macro_f1"], "delta": m["delta"],
                           "t_ci": m["t_ci"], "seed_ci": m["seed_ci"], "seeds_positive": m["seeds_positive"], "n": len(seeds),
                           "exact_p": exact, "sided": sided, "holm_p": m["holm_p"], "dz": m["dz"], "dz_ci": m["dz_ci"],
                           "t_p_two_sided": m["t_p_two_sided"], "crossed_macro_f1_ci": c["crossed"]["macro_f1_delta_ci"],
                           "accuracy_delta": a["delta"], "crossed_accuracy_ci": c["crossed"]["accuracy_delta_ci"],
                           "accuracy_seeds_positive": a["seeds_positive"],
                           "mcnemar_favoring_model": c["mcnemar_favoring_left"], "mcnemar_favoring_psn": c["mcnemar_favoring_right"]}
            v = values[key]
            dsname = NAMES[ds] + (", $T=16$" if ds == "hardvs30" else ", $T=32$")
            main.append(" & ".join([dsname, f"{MODEL[c['left']]} minus PSN", f2(v["psn_macro_f1"]), f2(v["model_macro_f1"]),
                                    f"${v['delta']:+.2f}\\;{ci(v['t_ci'])}$", f"{v['seeds_positive']}/{v['n']}",
                                    p_cell(exact) + ("" if sided == "one" else "$^{\\dagger}$"), p_cell(v["holm_p"]),
                                    f"${ci(v['crossed_macro_f1_ci'])}$"]) + r"\\")
            stats.append(" & ".join([NAMES[ds], f"{MODEL[c['left']]} minus PSN", f"${ci(v['seed_ci'])}$",
                                     f"${v['dz']:.2f}\\;[{v['dz_ci'][0]:.2f}, {v['dz_ci'][1]:.2f}]$", p_cell(v["t_p_two_sided"]),
                                     f"${v['accuracy_delta']:+.2f}\\;{ci(v['crossed_accuracy_ci'])}$",
                                     f"{v['accuracy_seeds_positive']}/{v['n']}",
                                     f"{v['mcnemar_favoring_model']}/{v['mcnemar_favoring_psn']}"]) + r"\\")
        if ds != "hardvs30":
            main.append("\\addlinespace[2pt]")
            stats.append("\\addlinespace[2pt]")
    tex["seven_seed_contrasts"] = main
    tex["seven_seed_stats"] = stats

    # per-seed records of every seven-seed run, and condition summaries
    seed_rows = []
    for study, analysis, _fam, ds in blocks:
        seeds = prot[study]["seeds"]
        prefix = "rep_" if study == "replication" else ""
        for j, model in enumerate(("psn", "a1", "a2")):
            dirs = [idx[study][prefix + model, ds, s] for s in seeds]
            det = [run_detail(d) for d in dirs]
            cond = analysis["conditions"][f"{ds}/{prefix}{model}"]
            entry = {"seeds": seeds, "seed_test_macro_f1": [d["test_macro_f1"] for d in det],
                     "seed_test_accuracy": [d["test_accuracy"] for d in det],
                     "seed_selected_epoch": [d["selected_epoch"] for d in det], "seed_executed_epochs": [d["executed_epochs"] for d in det],
                     "seed_validation_macro_f1": [d["validation_macro_f1"] for d in det],
                     "macro_f1": cond["macro_f1"], "macro_f1_seed_ci": cond["macro_f1_seed_ci"], "accuracy": cond["accuracy"],
                     "accuracy_seed_ci": cond["accuracy_seed_ci"], "selected_epoch": cond["selected_epoch"],
                     "executed_epochs_mean": float(np.mean([d["executed_epochs"] for d in det])), "cap_hits": cond["cap_hits"],
                     "train_accuracy_at_selected": cond["online_train_accuracy_at_selected"],
                     "validation_accuracy_at_selected": cond["validation_accuracy_at_selected"],
                     "validation_macro_f1": float(np.mean([d["validation_macro_f1"] for d in det])),
                     "train_accuracy_by_epoch": cond["online_train_accuracy_by_epoch"]}
            entry["validation_minus_test_macro_f1"] = entry["validation_macro_f1"] - entry["macro_f1"]
            entry["train_minus_validation_accuracy"] = entry["train_accuracy_at_selected"] - entry["validation_accuracy_at_selected"]
            if study == "dvs_lip_hardvs30":
                entry.update(recall_profile(dirs, CLASSES[ds]))
            values[f"{study}/{ds}/{MODEL[model]}"] = entry
            for metric, key, fmt in (("Acc.", "seed_test_accuracy", "{:.2f}"), ("F1", "seed_test_macro_f1", "{:.2f}"),
                                     ("Sel.\\ epoch", "seed_selected_epoch", "{:d}"), ("Exec.\\ epochs", "seed_executed_epochs", "{:d}")):
                first = metric == "Acc."
                mean = {"seed_test_accuracy": entry["accuracy"], "seed_test_macro_f1": entry["macro_f1"],
                        "seed_selected_epoch": entry["selected_epoch"], "seed_executed_epochs": entry["executed_epochs_mean"]}[key]
                seed_rows.append(" & ".join([NAMES[ds] if first and j == 0 else "", MODEL[model] if first else "", metric]
                                            + [fmt.format(v) for v in entry[key]]
                                            + [f"{mean:.2f}" if fmt == "{:.2f}" else f"{mean:.1f}"]) + r"\\")
        seed_rows.append("\\midrule")
        if ds == "dvs_gesture":
            tex["replication_per_seed"] = seed_rows[:-1]
            seed_rows = []
    tex["dvs_lip_hardvs30_per_seed"] = seed_rows[:-1]

    # main-text summary of DVS-Lip and HARDVS-30
    rows = []
    for ds in ("dvs_lip", "hardvs30"):
        for model in ("psn", "a1", "a2"):
            e = values[f"dvs_lip_hardvs30/{ds}/{MODEL[model]}"]
            rows.append(" & ".join([NAMES[ds] if model == "psn" else "", MODEL[model],
                                    f"{e['accuracy']:.2f} {uci(e['accuracy_seed_ci'])}", f"{e['macro_f1']:.2f} {uci(e['macro_f1_seed_ci'])}",
                                    f"{e['validation_macro_f1']:.2f}", f"{e['train_accuracy_at_selected']:.2f}",
                                    f"{e['median_class_recall']:.1f}", f"{e['zero_recall_classes']:.1f}", f"{e['selected_epoch']:.1f}"]) + r"\\")
        if ds == "dvs_lip":
            rows.append("\\midrule")
    tex["dvs_lip_hardvs30_main"] = rows

    # supplement: fit and generalization measures of every seven-seed condition
    rows = []
    for k, (study, ds) in enumerate((("replication", "cifar10_dvs"), ("replication", "dvs_gesture"),
                                     ("dvs_lip_hardvs30", "dvs_lip"), ("dvs_lip_hardvs30", "hardvs30"))):
        if k:
            rows.append("\\midrule")
        for model in ("psn", "a1", "a2"):
            e = values[f"{study}/{ds}/{MODEL[model]}"]
            label = (NAMES[ds] + (" (replication)" if study == "replication" else "")) if model == "psn" else ""
            rows.append(" & ".join([label, MODEL[model], f"{e['validation_macro_f1']:.2f}", f"{e['macro_f1']:.2f}",
                                    f"${e['validation_minus_test_macro_f1']:.2f}$", f"{e['train_accuracy_at_selected']:.2f}",
                                    f"{e['validation_accuracy_at_selected']:.2f}", f"${e['train_minus_validation_accuracy']:.2f}$",
                                    f"{e['selected_epoch']:.1f}", f"{e['executed_epochs_mean']:.1f}"]) + r"\\")
    tex["seven_seed_fit"] = rows

    # descriptive pooling of the replication with the five study seeds (not a test)
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for model in ("a1", "a2"):
            five = [(idx["replication"][model, ds, s], idx["replication"]["psn", ds, s]) for s in
                    sorted({r["seed"] for r in prot["replication"]["five_seed_runs"] if r["dataset"] == ds})]
            seven = [(idx["replication"]["rep_" + model, ds, s], idx["replication"]["rep_psn", ds, s]) for s in prot["replication"]["seeds"]]
            d_five = [100 * (clean_record(a)["macro_f1"] - clean_record(b)["macro_f1"]) for a, b in five]
            d_seven = [100 * (clean_record(a)["macro_f1"] - clean_record(b)["macro_f1"]) for a, b in seven]
            pooled = d_five + d_seven
            values[f"replication/{ds}/{MODEL[model]}-PSN/pooled"] = {
                "five_seed_deltas": d_five, "replication_seed_deltas": d_seven, "five_seed_mean": float(np.mean(d_five)),
                "replication_mean": float(np.mean(d_seven)), "pooled_mean": float(np.mean(pooled)), "pooled_n": len(pooled),
                "pooled_positive": int(sum(x > 0 for x in pooled)), "note": "descriptive pooling of 12 seeds; not a test"}


# ------------------------------------------------------------------------------------------- gain and learning rate
MATCHED_LABEL = {"diag_tau4": "Diagonal ($\\tau=4$)", "diag_tau8": "Diagonal ($\\tau=8$)",
                 "psn_lr1e-4": "PSN, temporal lr $10^{-4}$", "psn_lr1e-2": "PSN, temporal lr $10^{-2}$"}
CONTROL_LABEL = {"psn": "PSN", "psn_frozen_bias": "Frozen-bias PSN", "causal_psn": "Causal PSN", "psn_kernel_init": "Kernel-initialized PSN",
                 "learned_kernel_residual": "$K_{\\rm learned}+R$", "fixed_kernel_residual": "$K+R$", "a3": "A3",
                 "diagonal": "Diagonal ($\\tau=2$)", "a1": "A1 ($\\tau=2$)", "tau4": "Fixed $\\tau=4$", "tau8": "Fixed $\\tau=8$",
                 "uniform": "Causal uniform"}
GROUPS = [["psn", "psn_lr1e-4", "psn_lr1e-2", "psn_frozen_bias", "causal_psn", "psn_kernel_init"],
          ["learned_kernel_residual", "fixed_kernel_residual", "a3"],
          ["diagonal", "a1", "diag_tau4", "tau4", "diag_tau8", "tau8", "uniform"]]
SHORT = {"tau4": "$\\tau=4$", "tau8": "$\\tau=8$", "a1": "A1", "psn": "PSN", "psn_frozen_bias": "Frozen-bias PSN",
         "causal_psn": "Causal PSN", "psn_kernel_init": "Kernel-init.\\ PSN", "diag_tau2": "diagonal $\\tau=2$",
         "diag_tau4": "Diagonal $\\tau=4$", "diag_tau8": "Diagonal $\\tau=8$", "psn_lr1e-4": "PSN lr $10^{-4}$",
         "psn_lr1e-2": "PSN lr $10^{-2}$"}
SHORT_RIGHT = {**SHORT, "psn_frozen_bias": "frozen-bias PSN", "causal_psn": "causal PSN", "psn_kernel_init": "kernel-init.\\ PSN",
               "diag_tau4": "diagonal $\\tau=4$", "diag_tau8": "diagonal $\\tau=8$"}
FAMILY_LABEL = {"horizon_macro_f1": "Horizon", "psn_factors_macro_f1": "PSN factors", "init_macro_f1": "Initialization",
                "diagonal_gain_macro_f1": "Matched gain", "psn_temporal_lr_macro_f1": "Temporal lr"}


def controls(values: dict, tex: dict) -> None:
    ctrl = load("analysis_controls.json")
    ana = load("analysis_matched_controls.json")
    prot = load("protocol_matched_controls.json")
    idx = index(prot)
    seeds = prot["seeds"]
    rows_by_cond = {}
    for ds in ("cifar10_dvs", "dvs_gesture"):
        psn = np.array(ctrl["summary"][f"{ds}/psn"]["seed_macro_f1"])
        a1 = np.array(ctrl["summary"][f"{ds}/a1"]["seed_macro_f1"])
        # the reused PSN and A1 runs are the same runs in both analyses; check before pairing
        if not (np.allclose(psn, ana["conditions"][f"{ds}/psn"]["seed_macro_f1"]) and np.allclose(a1, ana["conditions"][f"{ds}/a1"]["seed_macro_f1"])):
            raise RuntimeError(f"{ds}: reused PSN/A1 differ between analysis_controls.json and analysis_matched_controls.json")
        for cond in MATCHED_LABEL:
            c = ana["conditions"][f"{ds}/{cond}"]
            f1 = np.array(c["seed_macro_f1"])
            dirs = [idx[cond, ds, s] for s in seeds]
            det = [run_detail(d) for d in dirs]
            e = {"accuracy": c["accuracy"], "macro_f1": c["macro_f1"], "macro_f1_seed_ci": c["macro_f1_seed_ci"],
                 "delta_macro_f1_vs_psn": float((f1 - psn).mean()), "delta_macro_f1_vs_a1": float((f1 - a1).mean()),
                 "train_accuracy_epoch_20": float(np.mean([d["train_accuracy_epoch_20"] for d in det])),
                 "train_accuracy_at_selected": c["online_train_accuracy_at_selected"],
                 "validation_accuracy_at_selected": c["validation_accuracy_at_selected"],
                 "validation_macro_f1": float(np.mean([d["validation_macro_f1"] for d in det])),
                 "seed_test_accuracy": c["seed_accuracy"], "seed_test_macro_f1": c["seed_macro_f1"],
                 "seed_selected_epoch": [d["selected_epoch"] for d in det], "seed_executed_epochs": [d["executed_epochs"] for d in det],
                 "selected_epoch": c["selected_epoch"], "executed_epochs_mean": float(np.mean([d["executed_epochs"] for d in det])),
                 "cap_hits": c["cap_hits"]}
            values[f"controls/{ds}/{cond}"] = e
            rows_by_cond[ds, cond] = e
        for cond in CONTROL_LABEL:
            s = ctrl["summary"][f"{ds}/{cond}"]
            rows_by_cond[ds, cond] = {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                                      "delta_macro_f1_vs_psn": s["delta_macro_f1_vs_psn"], "delta_macro_f1_vs_a1": s["delta_macro_f1_vs_a1"],
                                      "train_accuracy_epoch_20": s["online_train_accuracy_by_epoch"][TRAIN_EPOCH - 1]}
    rows = []
    for g, group in enumerate(GROUPS):
        if g:
            rows.append("\\midrule")
        for cond in group:
            cells = [CONTROL_LABEL.get(cond, MATCHED_LABEL.get(cond))]
            for ds in ("cifar10_dvs", "dvs_gesture"):
                e = rows_by_cond[ds, cond]
                cells += [f2(e["accuracy"]), f2(e["macro_f1"]), "--" if cond == "psn" else sd(e["delta_macro_f1_vs_psn"]),
                          "--" if cond == "a1" else sd(e["delta_macro_f1_vs_a1"]), f"{e['train_accuracy_epoch_20']:.1f}"]
            rows.append(" & ".join(cells) + r"\\")
    tex["kernel_factor_results_full"] = rows

    # contrast table: the three control families (unchanged) and the two matched-control families
    def cell(m, seeds_n, holm):
        return [f"${m['delta']:+.2f}\\;[{m['t_ci'][0]:+.2f}, {m['t_ci'][1]:+.2f}]$", f"{m['seeds_positive']}/{seeds_n}", p_cell(holm)]
    rows = []
    fams = [(f, ctrl["families"][f], "t_p_holm") for f in ("horizon_macro_f1", "psn_factors_macro_f1", "init_macro_f1")]
    fams += [(f, ana["families"][f], "holm_p") for f in ("diagonal_gain_macro_f1", "psn_temporal_lr_macro_f1")]
    for k, (fam, cons, hkey) in enumerate(fams):
        if k:
            rows.append("\\midrule")
        pairs = list(dict.fromkeys((r["left"], r["right"]) for r in cons))
        for i, (left, right) in enumerate(pairs):
            cells = [FAMILY_LABEL[fam] if i == 0 else "", f"{SHORT[left]} minus {SHORT_RIGHT[right]}"]
            for ds in ("cifar10_dvs", "dvs_gesture"):
                (r,) = [r for r in cons if r["dataset"] == ds and r["left"] == left and r["right"] == right]
                cells += cell(r["macro_f1"], 5, r["macro_f1"][hkey])
            rows.append(" & ".join(cells) + r"\\")
    tex["kernel_factor_contrasts_full"] = rows

    # supplement: full statistics of the two matched-control families, and per-seed results of their runs
    full, boot = [], []
    for k, fam in enumerate(("diagonal_gain_macro_f1", "psn_temporal_lr_macro_f1")):
        cons = ana["families"][fam]
        if k:
            full.append("\\midrule")
            boot.append("\\midrule")
        full.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{FAMILY_LABEL[fam]} family, {len(cons)} contrasts}}}}\\\\")
        boot.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{FAMILY_LABEL[fam]} family, {len(cons)} contrasts}}}}\\\\")
        for r in cons:  # protocol order: DVS-Gesture block first, as in the control tables of analyze_controls.py
            m, cr = r["macro_f1"], r["crossed"]["macro_f1_delta_ci"]
            lab = [NAMES[r["dataset"]], f"{SHORT[r['left']]} minus {SHORT_RIGHT[r['right']]}"]
            full.append(" & ".join(lab + [f"${m['delta']:+.2f}\\;{ci(m['t_ci'])}$", f"${m['dz']:.2f}\\;[{m['dz_ci'][0]:.2f}, {m['dz_ci'][1]:.2f}]$",
                                          f"{m['seeds_positive']}/5", p_cell(m["t_p_two_sided"]), p_cell(m["holm_p"]),
                                          p_cell(m["exact_p_two_sided"]),
                                          f"{r['mcnemar_favoring_left']}/{r['mcnemar_favoring_right']}"]) + r"\\")
            boot.append(" & ".join(lab + [f"${ci(m['seed_ci'])}$", f"${ci(cr)}$"]) + r"\\")
            values[f"controls/{fam}/{r['dataset']}/{r['left']}-{r['right']}"] = {
                "delta": m["delta"], "t_ci": m["t_ci"], "seed_ci": m["seed_ci"], "crossed_ci": cr, "dz": m["dz"], "dz_ci": m["dz_ci"],
                "seeds_positive": m["seeds_positive"], "t_p": m["t_p_two_sided"], "holm_p": m["holm_p"],
                "exact_p_two_sided": m["exact_p_two_sided"]}
    tex["controls_family"] = full
    tex["controls_bootstrap"] = boot
    seed_rows = []
    for d, ds in enumerate(("cifar10_dvs", "dvs_gesture")):
        if d:
            seed_rows.append("\\midrule")
        for c, cond in enumerate(MATCHED_LABEL):
            e = values[f"controls/{ds}/{cond}"]
            for metric, key, mean, fmt in (("Acc.", "seed_test_accuracy", e["accuracy"], "{:.2f}"),
                                           ("F1", "seed_test_macro_f1", e["macro_f1"], "{:.2f}"),
                                           ("Selected epoch", "seed_selected_epoch", e["selected_epoch"], "{:d}"),
                                           ("Executed epochs", "seed_executed_epochs", e["executed_epochs_mean"], "{:d}")):
                first = metric == "Acc."
                seed_rows.append(" & ".join([NAMES[ds] if first and c == 0 else "", MATCHED_LABEL[cond] if first else "", metric]
                                            + [fmt.format(v) for v in e[key]]
                                            + [f"{mean:.2f}" if fmt == "{:.2f}" else f"{mean:.1f}"]) + r"\\")
    tex["controls_per_seed"] = seed_rows


# ------------------------------------------------------------------------------------------------ dataset tables
def datasets(values: dict, tex: dict) -> None:
    prot = load("protocol_dvs_lip_hardvs30.json")
    rows = []
    for ds in ("dvs_lip", "hardvs30"):
        manifest = json.loads(Path(prot["split_manifests"][ds]).read_text())
        integrity = manifest["dataset_integrity"]
        values[f"manifest/{ds}"] = {"split_hash": manifest["split_hash"], "split_seed": manifest["split_seed"],
                                    **{k: integrity[k] for k in ("archive_md5", "archive_name", "file_count", "official_counts",
                                                                 "source", "validation", "derived_from") if k in integrity}}
        for split in ("train", "val", "test"):
            counts = np.array(sorted(Counter(r["label"] for r in manifest["splits"][split]).values()), dtype=float)
            e = {"samples": int(counts.sum()), "classes": len(counts), "min": int(counts.min()), "max": int(counts.max()),
                 "cv_percent": float(100 * counts.std(ddof=0) / counts.mean())}
            values[f"split/{ds}/{split}"] = e
            rows.append(" & ".join([NAMES[ds], split, str(e["samples"]), str(e["classes"]), f"{e['min']}--{e['max']}",
                                    f"{e['cv_percent']:.2f}"]) + r"\\")
    tex["split_characteristics_dvs_lip_hardvs30"] = rows
    idx = index(prot)
    trows = []
    for ds, T in (("dvs_lip", 32), ("hardvs30", 16)):
        run_dir = idx["psn", ds, 42]
        recs = per_sample(run_dir, clean_record(run_dir))
        dur = [r["duration"] * UNIT_TO_MS[ds] for r in recs]
        ev = [r["event_count"] for r in recs]
        act = [r["active_bin_fraction"] for r in recs]
        e = {"split": "test", "samples": len(recs), "classes": CLASSES[ds], "mean_duration_ms": st.mean(dur),
             "median_duration_ms": st.median(dur), "mean_bin_duration_ms": st.mean(dur) / T, "mean_events_per_recording": st.mean(ev),
             "mean_events_per_bin": st.mean(ev) / T, "mean_active_bin_fraction": st.mean(act)}
        values[f"temporal/{ds}/T{T}"] = e
        trows.append(" & ".join([NAMES[ds], str(T), str(e["classes"]), f"{e['mean_duration_ms']:.0f}", f"{e['mean_bin_duration_ms']:.1f}",
                                 f"{e['mean_events_per_recording']:.0f}", f"{e['mean_events_per_bin']:.0f}",
                                 f"{e['mean_active_bin_fraction']:.3f}"]) + r"\\")
    tex["temporal_stats_dvs_lip_hardvs30"] = trows
    hours = {}
    for line in (EVIDENCE / "queue_events_dvs_lip_hardvs30.jsonl").read_text().splitlines():
        ev = json.loads(line)
        if ev["kind"] == "train_done" and ev["worker"] != "gate":
            hours.setdefault(ev["run"].split("__")[1], []).append(ev["hours"])
    for ds, h in hours.items():
        values[f"run_hours/{ds}"] = {"runs": len(h), "total": sum(h), "min": min(h), "max": max(h), "median": st.median(h)}


# ---------------------------------------------------------------------------------------- reset switch, backbones
def reset_backbones(values: dict, tex: dict) -> None:
    base = EVIDENCE / "reset_switch_backbones"
    val = json.loads((base / "validation" / "completion.json").read_text())["summary"]
    test = json.loads((base / "test" / "completion.json").read_text())["summary"]
    recs = json.loads((base / "test" / "per_checkpoint.json").read_text())["records"]
    if not all(r["replay_matches"] and r["states_unchanged"] for r in recs):
        raise RuntimeError("reset switch replay gate not passed")
    arch = {"vgg_small": "VGG", "vgg_small_half": "Half VGG", "spiking_resnet18": "ResNet-18"}
    rows = []
    for d, ds in enumerate(("cifar10_dvs", "dvs_gesture")):
        if d:
            rows.append("\\midrule")
        for b in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            key = f"{ds}/{b}"
            for model, label in (("lpsn_a1_lif_init", "A1: add reset"), ("lpsn_a2_soft", "A2: remove reset")):
                v, t = val[key][model], test[key][model]
                values[f"reset_backbones/{key}/{model}"] = {"validation": v, "test": t}
                rows.append(" & ".join([NAMES[ds] if (b == "vgg_small" and model == "lpsn_a1_lif_init") else "",
                                        arch[b] if model == "lpsn_a1_lif_init" else "", label,
                                        f2(v["baseline_macro_f1"]), f2(v["switched_macro_f1"]), sd(v["delta_macro_f1"]),
                                        f2(t["baseline_macro_f1"]), f2(t["switched_macro_f1"]), sd(t["delta_macro_f1"]),
                                        f"{t['seeds_up']}/5"]) + r"\\")
            values[f"reset_backbones/{key}/two_by_two"] = {
                "test_no_reset_a2_weights_minus_a1_weights": test[key]["no_reset_dynamics_a2_weights_minus_a1_weights"],
                "test_reset_a2_weights_minus_a1_weights": test[key]["reset_dynamics_a2_weights_minus_a1_weights"]}
    tex["reset_switch_backbones"] = rows
    up = {"a1_add_reset_test_up": sum(test[k]["lpsn_a1_lif_init"]["seeds_up"] for k in test),
          "a2_remove_reset_test_up": sum(test[k]["lpsn_a2_soft"]["seeds_up"] for k in test),
          "a1_add_reset_validation_up": sum(val[k]["lpsn_a1_lif_init"]["seeds_up"] for k in val),
          "a2_remove_reset_validation_up": sum(val[k]["lpsn_a2_soft"]["seeds_up"] for k in val),
          "checkpoints_per_variant": 5 * len(test)}
    for model, tag in (("lpsn_a1_lif_init", "a1_add_reset"), ("lpsn_a2_soft", "a2_remove_reset")):
        for split, name in (("validation", "validation"), ("test", "test")):
            per = json.loads((base / split / "per_checkpoint.json").read_text())["records"]
            sel = [r for r in per if r["trained_model"] == model]
            up[f"{tag}_{name}_down"] = sum(r["delta_macro_f1"] < 0 for r in sel)
            up[f"{tag}_{name}_unchanged"] = sum(r["delta_macro_f1"] == 0 for r in sel)
    d1 = [test[k]["lpsn_a1_lif_init"]["delta_macro_f1"] for k in test]
    d2 = [test[k]["lpsn_a2_soft"]["delta_macro_f1"] for k in test]
    up.update({"a1_add_reset_test_delta_range": [min(d1), max(d1)], "a2_remove_reset_test_delta_range": [min(d2), max(d2)]})
    values["reset_backbones/summary"] = up


# ------------------------------------------------------------------------------- secondary and sensitivity analyses
def secondary(values: dict, tex: dict) -> None:
    """Secondary analyses listed in the protocols (A2 minus A1, pooled twelve-seed intervals, online training accuracy at
    epochs 2, 10 and 20), a post hoc pooled-Holm sensitivity analysis of all A1-versus-PSN-variant contrasts, fitting speed
    at a common epoch, and the correlation of selected epoch with test macro-F1 within each condition of these studies."""
    prot = {"replication": load("protocol_replication.json"), "dvs_lip_hardvs30": load("protocol_dvs_lip_hardvs30.json"),
            "matched_controls": load("protocol_matched_controls.json")}
    idx = {k: index(v) for k, v in prot.items()}
    f1 = lambda d: 100 * clean_record(d)["macro_f1"]  # noqa: E731
    # A2 minus A1 per dataset, exact two-sided signed-rank p (descriptive, as prespecified)
    rows = []
    for study, ds, prefix in (("replication", "cifar10_dvs", "rep_"), ("replication", "dvs_gesture", "rep_"),
                              ("dvs_lip_hardvs30", "dvs_lip", ""), ("dvs_lip_hardvs30", "hardvs30", "")):
        seeds = prot[study]["seeds"]
        d = np.array([f1(idx[study][prefix + "a2", ds, s]) - f1(idx[study][prefix + "a1", ds, s]) for s in seeds])
        e = {"delta": float(d.mean()), "seed_deltas": d.tolist(), "t_ci": paired_t(d, "two-sided")["t_ci"],
             "seeds_favoring_a2": int((d > 0).sum()), "n": len(seeds), "exact_p_two_sided": exact_signed_rank(list(d))["p_two_sided"]}
        values[f"{study}/{ds}/A2-A1"] = e
        rows.append(" & ".join([NAMES[ds] + (" (replication)" if study == "replication" else ""), f"${e['delta']:+.2f}\\;{ci(e['t_ci'])}$",
                                f"{e['seeds_favoring_a2']}/{e['n']}", p_cell(e["exact_p_two_sided"])]) + r"\\")
    tex["seven_seed_a2_a1"] = rows
    # pooled twelve-seed intervals (descriptive)
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for model in ("A1", "A2"):
            e = values[f"replication/{ds}/{model}-PSN/pooled"]
            e["pooled_seed_ci"] = seed_ci(e["five_seed_deltas"] + e["replication_seed_deltas"])
    # post hoc sensitivity: factor, initialization and learning-rate contrasts pooled into one Holm family
    ctrl = load("analysis_controls.json")["families"]
    ana = load("analysis_matched_controls.json")["families"]
    rows = [(r["dataset"], r["left"], r["right"], r["macro_f1"]["t_p"], r["macro_f1"]["t_p_holm"], fam)
            for fam in ("psn_factors_macro_f1", "init_macro_f1") for r in ctrl[fam]]
    rows += [(r["dataset"], r["left"], r["right"], r["macro_f1"]["t_p_two_sided"], r["macro_f1"]["holm_p"], "psn_temporal_lr_macro_f1")
             for r in ana["psn_temporal_lr_macro_f1"]]
    adj = holm([r[3] for r in rows])
    out = [{"dataset": r[0], "left": r[1], "right": r[2], "family": r[5], "t_p": r[3], "holm_own_family": r[4], "holm_pooled_20": a}
           for r, a in zip(rows, adj)]
    a1 = [o for o in out if o["left"] == "a1"]
    values["controls/pooled_holm_20"] = {
        "note": "post hoc; factor (8), initialization (4) and learning-rate (8) contrasts pooled into one 20-contrast Holm family",
        "contrasts": out, "a1_vs_variants": len(a1), "a1_vs_variants_below_005_own_families": sum(o["holm_own_family"] < 0.05 for o in a1),
        "a1_vs_variants_below_005_pooled": sum(o["holm_pooled_20"] < 0.05 for o in a1)}
    # fitting speed: mean online training accuracy in epoch 20 and mean selected epoch
    summary = load("analysis_controls.json")["summary"]
    speed = {}
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for m in ("psn", "a1", "a2"):
            e = summary[f"{ds}/{m}"]
            speed[f"study_seeds/{ds}/{MODEL[m]}"] = {"epoch_20": e["online_train_accuracy_by_epoch"][TRAIN_EPOCH - 1],
                                                     "selected_epoch": e["selected_epoch"],
                                                     "at_selected": e["online_train_accuracy_at_selected"]}
    for m, name in (("psn", "PSN"), ("lpsn_a1_lif_init", "A1"), ("lpsn_a2_soft", "A2")):
        dets = [run_detail(HARDVS_MAIN / "hardvs" / m / "T16" / f"seed_{s}") for s in (42, 123, 256, 512, 1024)]
        speed[f"study_seeds/hardvs/{name}"] = {"epoch_20": float(np.mean([d["train_accuracy_epoch_20"] for d in dets])),
                                              "selected_epoch": float(np.mean([d["selected_epoch"] for d in dets])),
                                              "at_selected": float(np.mean([d["train_accuracy_at_selected"] for d in dets]))}
    for study, ds in (("replication", "cifar10_dvs"), ("replication", "dvs_gesture"), ("dvs_lip_hardvs30", "dvs_lip"),
                      ("dvs_lip_hardvs30", "hardvs30")):
        for m in ("PSN", "A1", "A2"):
            e = values[f"{study}/{ds}/{m}"]
            speed[f"{study}/{ds}/{m}"] = {"epoch_20": e["train_accuracy_by_epoch"]["20"], "selected_epoch": e["selected_epoch"],
                                         "at_selected": e["train_accuracy_at_selected"]}
    for key in {k.rsplit("/", 1)[0] for k in speed}:
        speed[f"{key}/A2_minus_A1_epoch_20"] = speed[f"{key}/A2"]["epoch_20"] - speed[f"{key}/A1"]["epoch_20"]
    values["fit_speed"] = speed
    rows = []
    for key, label in (("study_seeds/cifar10_dvs", "CIFAR10-DVS, study seeds"), ("replication/cifar10_dvs", "CIFAR10-DVS, replication"),
                       ("study_seeds/dvs_gesture", "DVS-Gesture, study seeds"), ("replication/dvs_gesture", "DVS-Gesture, replication"),
                       ("dvs_lip_hardvs30/dvs_lip", "DVS-Lip"), ("study_seeds/hardvs", "HARDVS"), ("dvs_lip_hardvs30/hardvs30", "HARDVS-30")):
        cells = [label]
        for m in ("PSN", "A1", "A2"):
            e = speed[f"{key}/{m}"]
            cells += [f"{e['epoch_20']:.1f}", f"{e['at_selected']:.1f}", f"{e['selected_epoch']:.1f}"]
        rows.append(" & ".join(cells) + r"\\")
    tex["fit_speed"] = rows
    # selected epoch versus test macro-F1 within each condition (Pearson r over seeds)
    corr = {}
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for cond in MATCHED_LABEL:
            e = values[f"controls/{ds}/{cond}"]
            corr[f"controls/{ds}/{cond}"] = float(np.corrcoef(e["seed_selected_epoch"], e["seed_test_macro_f1"])[0, 1])
    for study, ds in (("replication", "cifar10_dvs"), ("replication", "dvs_gesture"), ("dvs_lip_hardvs30", "dvs_lip"),
                      ("dvs_lip_hardvs30", "hardvs30")):
        for m in ("PSN", "A1", "A2"):
            e = values[f"{study}/{ds}/{m}"]
            corr[f"{study}/{ds}/{m}"] = float(np.corrcoef(e["seed_selected_epoch"], e["seed_test_macro_f1"])[0, 1])
    values["selected_epoch_vs_test_macro_f1_pearson"] = corr
    # online training accuracy at epochs 2, 10 and 20 for the matched controls (with PSN, A1 and the tau=2 diagonal)
    rows = []
    for cond, label in (("psn", "PSN"), ("psn_lr1e-4", MATCHED_LABEL["psn_lr1e-4"]), ("psn_lr1e-2", MATCHED_LABEL["psn_lr1e-2"]),
                        ("a1", "A1 ($\\tau=2$)"), ("diagonal", "Diagonal ($\\tau=2$)"), ("diag_tau4", MATCHED_LABEL["diag_tau4"]),
                        ("tau4", "Fixed $\\tau=4$"), ("diag_tau8", MATCHED_LABEL["diag_tau8"]), ("tau8", "Fixed $\\tau=8$")):
        cells = [label]
        for ds in ("cifar10_dvs", "dvs_gesture"):
            if cond in MATCHED_LABEL:
                by = load("analysis_matched_controls.json")["conditions"][f"{ds}/{cond}"]["online_train_accuracy_by_epoch"]
                vals = [by[str(e)] for e in (2, 10, 20)]
            else:
                by = summary[f"{ds}/{cond}"]["online_train_accuracy_by_epoch"]
                vals = [by[e - 1] for e in (2, 10, 20)]
            values[f"controls/{ds}/{cond}/train_epochs_2_10_20"] = vals
            cells += [f"{v:.1f}" for v in vals]
        rows.append(" & ".join(cells) + r"\\")
    tex["controls_fit_epochs"] = rows


def main() -> None:
    values, tex = {}, {}
    seven_seed(values, tex)
    controls(values, tex)
    datasets(values, tex)
    reset_backbones(values, tex)
    secondary(values, tex)
    (EVIDENCE / "study_tables.json").write_text(json.dumps(values, indent=1))
    TEX.mkdir(exist_ok=True)
    for name, rows in tex.items():
        (TEX / f"{name}.tex").write_text("\n".join(rows) + "\n")
        print(f"== {name}\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
