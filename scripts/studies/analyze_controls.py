"""Prespecified analysis of the control runs (horizon and PSN-factor families of protocol.json, initialization family of
protocol_kernel_init.json) with shared baselines.

Primary: two-sided paired t-test on five seed differences of test macro-F1, Holm within each family.
Secondary: exact two-sided signed-rank, d_z with noncentral-t CI, crossed seed x example bootstrap, per-seed McNemar.
Descriptive: integration-horizon curve (diagonal, A1, tau4, tau8, uniform) and the one-factor ladder. The results table also
carries the component-study conditions A3 and the learned-kernel residual (K_learned + R, model lpsn_a4a_frozen_bias);
neither enters a family. A3 is a reused baseline of the frozen protocol; the learned-kernel residual runs are checked
against the architecture-and-component protocol and their run_audit.json records before use, and their hashes are
recorded.
Writes evidence/analysis_controls.json, controls_pooled_holm.json (post hoc pooled-Holm sensitivity),
controls_stopping.json (selected epochs and test macro-F1 per seed), and evidence/tex/{kernel_factor_results,
kernel_factor_per_seed,kernel_factor_family,kernel_factor_bootstrap,kernel_factor_contrasts}.tex;
kernel_factor_contrasts.tex is the compact main-text contrast table (one row per contrast, datasets side by side) and
kernel_factor_family.tex (tests and effect sizes) and kernel_factor_bootstrap.tex (bootstrap intervals) the full
per-contrast tables for the supplement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, PIPELINE_EVIDENCE, SEEDS  # noqa: E402
from scripts.common.stats_lib import (clean_record, crossed_example_bootstrap, dz_ci, exact_signed_rank, holm,  # noqa: E402
                                      mcnemar_exact, paired_t, predictions, seed_ci)

PROTOCOL = json.loads((EVIDENCE / "protocol.json").read_text())
KERNEL_INIT = (json.loads((EVIDENCE / "protocol_kernel_init.json").read_text())
               if (EVIDENCE / "protocol_kernel_init.json").exists() else None)
ARCHITECTURE_PROTOCOL = json.loads((PIPELINE_EVIDENCE / "protocol.json").read_text())
NAMES = {"cifar10_dvs": "CIFAR10-DVS", "dvs_gesture": "DVS-Gesture"}
CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11}
LABEL = {"psn": "PSN", "psn_frozen_bias": "Frozen-bias PSN", "causal_psn": "Causal PSN", "fixed_kernel_residual": "$K+R$",
         "a1": "A1 ($\\tau=2$)", "tau4": "Fixed $\\tau=4$", "tau8": "Fixed $\\tau=8$", "diagonal": "Diagonal", "uniform": "Causal uniform",
         "a2": "A2", "a3": "A3", "psn_kernel_init": "Kernel-initialized PSN", "learned_kernel_residual": "$K_{\\rm learned}+R$"}
# component-study conditions used descriptively but absent from the frozen protocol's reused baselines: condition -> model
COMPONENT_DESCRIPTIVE = {"learned_kernel_residual": "lpsn_a4a_frozen_bias"}
CONDITIONS = ["psn", "psn_frozen_bias", "causal_psn", "psn_kernel_init", "learned_kernel_residual", "fixed_kernel_residual", "a3",
              "a1", "a2", "diagonal", "tau4", "tau8", "uniform"]
# results-table rows: free matrix; learned restrictions around K; fixed operators by integration horizon
TABLE_GROUPS = [["psn", "psn_frozen_bias", "causal_psn", "psn_kernel_init"],
                ["learned_kernel_residual", "fixed_kernel_residual", "a3"],
                ["diagonal", "a1", "tau4", "tau8", "uniform"]]
_PROVENANCE: dict[str, dict] = {}
FAMILY_LABEL = {"horizon_macro_f1": "Horizon", "psn_factors_macro_f1": "PSN factors", "init_macro_f1": "Initialization"}
# short contrast labels for the compact main-text table (left side capitalized, right side as it reads after "minus")
SHORT = {"tau4": "$\\tau=4$", "tau8": "$\\tau=8$", "a1": "A1", "psn": "PSN", "psn_frozen_bias": "Frozen-bias PSN",
         "causal_psn": "Causal PSN", "psn_kernel_init": "Kernel-init.\\ PSN"}
SHORT_RIGHT = {**SHORT, "psn_frozen_bias": "frozen-bias PSN", "causal_psn": "causal PSN", "psn_kernel_init": "kernel-init.\\ PSN"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def component_dir(cond: str, dataset: str, seed: int) -> Path:
    """Run directory of a component-study run, verified against the architecture-and-component protocol and the run's
    audit record (run_audit.json)."""
    model = COMPONENT_DESCRIPTIVE[cond]
    entries = [r for r in ARCHITECTURE_PROTOCOL["runs"] if r["study"] == "components" and r["architecture"] == "vgg_small"
               and r["model"] == model and r["dataset"] == dataset and r["seed"] == seed]
    if len(entries) != 1:
        raise RuntimeError(f"{cond}/{dataset}/{seed}: {len(entries)} architecture-and-component protocol entries")
    run_dir = Path(entries[0]["run_dir"])
    key = str(run_dir)
    if key not in _PROVENANCE:
        done = json.loads((run_dir / "train_result.json").read_text())
        audit = json.loads((run_dir / "run_audit.json").read_text())
        checkpoint = sha256(run_dir / "checkpoint_best.pt")
        ledger = [x for x in (run_dir / "test_evaluation_ledger.jsonl").read_text().splitlines() if x.strip()]
        problems = [name for name, ok in (
            ("config hash differs from the architecture-and-component protocol",
             done["config_hash"] == entries[0]["config_hash"] == audit["config_hash"]),
            ("run audit not complete", audit["status"] == "complete"),
            ("not exactly one test evaluation", audit["test_evaluations"] == 1 and len(ledger) == 1),
            ("checkpoint changed after the run audit", checkpoint == done["checkpoint_sha256"] == audit["checkpoint_sha256"]),
            ("selected epoch differs from the run audit", done["best_epoch"] == audit["selected_epoch"])) if not ok]
        if problems:
            raise RuntimeError(f"{run_dir}: {problems}")
        record = clean_record(run_dir)
        per_sample = Path(record["per_sample_path"])
        per_sample = per_sample if per_sample.is_absolute() else run_dir / per_sample.name
        _PROVENANCE[key] = {"condition": cond, "model": model, "dataset": dataset, "seed": seed, "run_dir": key,
                            "architecture_protocol_hash": ARCHITECTURE_PROTOCOL["protocol_hash"], "config_hash": done["config_hash"],
                            "checkpoint_sha256": checkpoint, "per_sample": str(per_sample), "per_sample_sha256": sha256(per_sample)}
    return run_dir


def run_dirs(cond: str, dataset: str) -> list[Path]:
    if cond in ("tau4", "tau8", "psn_frozen_bias", "causal_psn"):
        rows = {r["seed"]: Path(r["run_dir"]) for r in PROTOCOL["runs"] if r["condition"] == cond and r["dataset"] == dataset}
        return [rows[s] for s in SEEDS]
    if cond == "psn_kernel_init":
        rows = {r["seed"]: Path(r["run_dir"]) for r in KERNEL_INIT["runs"] if r["condition"] == cond and r["dataset"] == dataset}
        return [rows[s] for s in SEEDS]
    if cond in COMPONENT_DESCRIPTIVE:
        return [component_dir(cond, dataset, s) for s in SEEDS]
    base = {r["seed"]: Path(r["run_dir"]) for r in PROTOCOL["reused_baselines"] if r["name"] == cond and r["dataset"] == dataset}
    return [base[s] for s in SEEDS]


def online_fit(run_dir: Path) -> dict:
    """Online training accuracy (collected while weights change within each epoch; dropout active), percent, and validation
    accuracy and macro-F1 of the selected epoch (complete validation split, evaluation mode, as recorded during training)."""
    rows = sorted((json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()), key=lambda r: r["epoch"])
    best = json.loads((run_dir / "train_result.json").read_text())["best_epoch"]
    sel = next(r for r in rows if r["epoch"] == best)
    if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
        raise RuntimeError(f"{run_dir}: epochs are not 1..{len(rows)}")
    return {"max_train": 100 * max(r["train"]["accuracy"] for r in rows), "train_at_selected": 100 * sel["train"]["accuracy"],
            "val_at_selected": 100 * sel["validation"]["accuracy"], "val_macro_f1_at_selected": 100 * sel["validation"]["macro_f1"],
            "train_by_epoch": [100 * r["train"]["accuracy"] for r in rows]}


def metric(dirs, key):
    return np.array([100 * clean_record(d)[key] for d in dirs])


def contrast(dataset, left, right):
    ld, rd = run_dirs(left, dataset), run_dirs(right, dataset)
    out = {"dataset": dataset, "left": left, "right": right}
    for key in ("macro_f1", "accuracy"):
        d = metric(ld, key) - metric(rd, key)
        pt = paired_t(d, "two-sided")
        out[key] = {"delta": float(d.mean()), "seed_deltas": d.tolist(), "seed_ci": seed_ci(list(d)), "t_ci": pt["t_ci"],
                    "t": pt["t"], "t_p": pt["p"], "signed_rank_p": exact_signed_rank(list(d))["p_two_sided"],
                    **dz_ci(d), "seeds_positive": int((d > 0).sum())}
    labels, lp, _ = predictions(ld)
    labels2, rp, _ = predictions(rd)
    assert np.array_equal(labels, labels2)
    out["crossed"] = crossed_example_bootstrap(labels, lp, rp, CLASSES[dataset])
    mc = [mcnemar_exact(labels, lp[i], rp[i]) for i in range(len(SEEDS))]
    out["mcnemar"] = mc
    out["mcnemar_favoring_left"] = sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] > m["right_only_correct"])
    out["mcnemar_favoring_right"] = sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] < m["right_only_correct"])
    return out


def preview(dataset: str) -> None:
    """One-dataset look after that dataset's test evaluations (descriptive; the families pool both datasets)."""
    out = {"dataset": dataset, "note": "preview only; prespecified Holm families pool both datasets", "contrasts": [], "summary": {}}
    fams = dict(PROTOCOL["families"])
    if KERNEL_INIT is not None:
        fams.update(KERNEL_INIT["families"])
    for fam, members in fams.items():
        for m in members:
            if m["dataset"] == dataset:
                r = contrast(dataset, m["left"], m["right"])
                out["contrasts"].append({"family": fam, **r})
                mf = r["macro_f1"]
                print(f"{fam:22s} {m['left']}-{m['right']}: d={mf['delta']:+.2f} tCI=[{mf['t_ci'][0]:+.2f},{mf['t_ci'][1]:+.2f}] "
                      f"p={mf['t_p']:.4f} dz={mf['dz']:.2f} pos={mf['seeds_positive']}/5 McN {r['mcnemar_favoring_left']}/{r['mcnemar_favoring_right']}")
    summary = {f"{dataset}/{cond}": summarize(dataset, cond) for cond in CONDITIONS}
    add_reference_deltas(summary, (dataset,))
    for cond in CONDITIONS:
        e = summary[f"{dataset}/{cond}"]
        out["summary"][cond] = e
        print(f"{cond:24s} acc={e['accuracy']:.2f} f1={e['macro_f1']:.2f} seeds={np.round(e['seed_macro_f1'], 2).tolist()}")
    out["descriptive_baseline_provenance"] = [p for p in _PROVENANCE.values() if p["dataset"] == dataset]
    (EVIDENCE / f"controls_preview_{dataset}.json").write_text(json.dumps(out, indent=1))


def family_only(fam: str) -> None:
    """One family across both datasets once all of its runs are test-evaluated (Holm within the family); the full analysis
    recomputes it identically. Writes evidence/controls_family_<fam>.json."""
    fams = dict(PROTOCOL["families"])
    if KERNEL_INIT is not None:
        fams.update(KERNEL_INIT["families"])
    rows = [contrast(m["dataset"], m["left"], m["right"]) for m in fams[fam]]
    for r, a in zip(rows, holm([r["macro_f1"]["t_p"] for r in rows])):
        r["macro_f1"]["t_p_holm"] = a
    conds = list(dict.fromkeys(c for m in fams[fam] for c in (m["left"], m["right"])))
    summary = {f"{ds}/{c}": summarize(ds, c) for ds in ("cifar10_dvs", "dvs_gesture") for c in conds}
    for r in rows:
        m = r["macro_f1"]
        print(f"{fam} {r['dataset']:11s} {r['left']}-{r['right']}: d={m['delta']:+.2f} tCI=[{m['t_ci'][0]:+.2f},{m['t_ci'][1]:+.2f}] "
              f"bootCI=[{m['seed_ci'][0]:+.2f},{m['seed_ci'][1]:+.2f}] p={m['t_p']:.4f} holm={m['t_p_holm']:.4f} dz={m['dz']:.2f} "
              f"pos={m['seeds_positive']}/5 SR={m['signed_rank_p']:.4f} McN {r['mcnemar_favoring_left']}/{r['mcnemar_favoring_right']}")
    for k, v in summary.items():
        print(k, f"acc={v['accuracy']:.2f} f1={v['macro_f1']:.2f} seeds={np.round(v['seed_macro_f1'], 2).tolist()} "
              f"train@sel={v['online_train_accuracy_at_selected']:.1f} maxtrain={v['max_online_train_accuracy']:.1f}")
    (EVIDENCE / f"controls_family_{fam}.json").write_text(json.dumps({"family": fam, "contrasts": rows, "summary": summary},
                                                                      indent=1))


def summarize(dataset: str, cond: str) -> dict:
    """Five-seed test summary of one condition, with optimization and online-fit measures."""
    dirs = run_dirs(cond, dataset)
    f1, acc = metric(dirs, "macro_f1"), metric(dirs, "accuracy")
    epochs = [json.loads((d / "train_result.json").read_text()) for d in dirs]
    fit = [online_fit(d) for d in dirs]
    common = min(len(f["train_by_epoch"]) for f in fit)  # epochs executed by every seed
    return {"macro_f1": float(f1.mean()), "macro_f1_ci": seed_ci(list(f1)), "accuracy": float(acc.mean()),
            "max_online_train_accuracy": float(np.mean([f["max_train"] for f in fit])),
            "online_train_accuracy_at_selected": float(np.mean([f["train_at_selected"] for f in fit])),
            "validation_accuracy_at_selected": float(np.mean([f["val_at_selected"] for f in fit])),
            "validation_macro_f1_at_selected": float(np.mean([f["val_macro_f1_at_selected"] for f in fit])),
            "online_train_accuracy_by_epoch": [float(np.mean([f["train_by_epoch"][e] for f in fit])) for e in range(common)],
            "seed_max_online_train_accuracy": [f["max_train"] for f in fit],
            "accuracy_ci": seed_ci(list(acc)), "seed_macro_f1": f1.tolist(), "seed_accuracy": acc.tolist(),
            "seed_selected_epoch": [e["best_epoch"] for e in epochs], "seed_executed_epochs": [e["executed_epochs"] for e in epochs],
            "selected_epoch": float(np.mean([e["best_epoch"] for e in epochs])),
            "executed_epochs": float(np.mean([e["executed_epochs"] for e in epochs])),
            "trainable_parameters": epochs[0]["trainable_parameter_count"]}


def add_reference_deltas(summary: dict, datasets: tuple[str, ...]) -> None:
    """Paired mean macro-F1 differences of each condition to PSN and to A1 (the results table's Delta columns), in place."""
    for ds in datasets:
        psn, a1 = np.array(summary[f"{ds}/psn"]["seed_macro_f1"]), np.array(summary[f"{ds}/a1"]["seed_macro_f1"])
        for cond in CONDITIONS:
            f1 = np.array(summary[f"{ds}/{cond}"]["seed_macro_f1"])
            summary[f"{ds}/{cond}"]["delta_macro_f1_vs_psn"] = float((f1 - psn).mean())
            summary[f"{ds}/{cond}"]["delta_macro_f1_vs_a1"] = float((f1 - a1).mean())


TRAIN_EPOCH = 20  # every run of every condition executed at least 20 epochs (patience 15 after a best epoch >= 5)


def results_rows(summary: dict, datasets: tuple[str, ...] = ("cifar10_dvs", "dvs_gesture")) -> list[str]:
    """Results-table rows (both datasets side by side): Acc., F1, paired mean F1 difference to PSN and to A1, and the mean
    online training accuracy in epoch TRAIN_EPOCH, which every run reached (a common point instead of the selected epoch,
    which early stopping places at different epochs)."""
    for key, e in summary.items():
        if len(e["online_train_accuracy_by_epoch"]) < TRAIN_EPOCH:
            raise RuntimeError(f"{key}: a run executed fewer than {TRAIN_EPOCH} epochs")
    tex = []
    for group_index, group in enumerate(TABLE_GROUPS):
        if group_index:
            tex.append("\\midrule")
        for cond in group:
            cells = [LABEL[cond]]
            for ds in datasets:
                e = summary[f"{ds}/{cond}"]
                cells += [f"{e['accuracy']:.2f}", f"{e['macro_f1']:.2f}",
                          "--" if cond == "psn" else f"${e['delta_macro_f1_vs_psn']:+.2f}$",
                          "--" if cond == "a1" else f"${e['delta_macro_f1_vs_a1']:+.2f}$",
                          f"{e['online_train_accuracy_by_epoch'][TRAIN_EPOCH - 1]:.1f}"]
            tex.append(" & ".join(cells) + r"\\")
    return tex


def p_cell(p: float) -> str:
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def compact_contrast_rows(families: dict, datasets: tuple[str, ...] = ("cifar10_dvs", "dvs_gesture")) -> list[str]:
    """Main-text contrast table: one row per prespecified contrast, datasets side by side (macro-F1 delta with t-based 95% CI,
    seeds favoring the left model, Holm-adjusted paired t p-value within the family across both datasets)."""
    tex = []
    for fam_index, (fam, rows) in enumerate(families.items()):
        if fam_index:
            tex.append("\\midrule")
        pairs = list(dict.fromkeys((r["left"], r["right"]) for r in rows))  # protocol order of first appearance
        for i, (left, right) in enumerate(pairs):
            cells = [FAMILY_LABEL[fam] if i == 0 else "", f"{SHORT[left]} minus {SHORT_RIGHT[right]}"]
            for ds in datasets:
                match = [r for r in rows if r["dataset"] == ds and r["left"] == left and r["right"] == right]
                if len(match) != 1:
                    raise RuntimeError(f"{fam}: {len(match)} rows for {ds} {left}-{right}")
                m = match[0]["macro_f1"]
                cells += [f"${m['delta']:+.2f}\\;[{m['t_ci'][0]:+.2f}, {m['t_ci'][1]:+.2f}]$", f"{m['seeds_positive']}/5",
                          p_cell(m["t_p_holm"])]
            tex.append(" & ".join(cells) + r"\\")
    return tex


def family_table_rows(families: dict, bootstrap: bool = False) -> list[str]:
    """Supplement tables of every prespecified contrast, grouped by family. Default: mean macro-F1 difference with t-based
    interval, d_z with its noncentral-t interval, seeds favoring the left model, raw and Holm-adjusted paired t p-values, the
    unadjusted exact two-sided signed-rank p-value, and seeds with a McNemar p<0.05 favoring the left / right model.
    bootstrap=True: the percentile seed-bootstrap and crossed seed-and-example intervals of the same contrasts."""
    ncol = 4 if bootstrap else 9
    tex = []
    for fam_index, (fam, rows) in enumerate(families.items()):
        if fam_index:
            tex.append("\\midrule")
        tex.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{FAMILY_LABEL[fam]} family, {len(rows)} contrasts}}}}\\\\")
        for r in rows:
            m, cr = r["macro_f1"], r["crossed"]["macro_f1_delta_ci"]
            cells = [NAMES[r["dataset"]], f"{SHORT[r['left']]} minus {SHORT_RIGHT[r['right']]}"]
            if bootstrap:
                cells += [f"$[{m['seed_ci'][0]:+.2f}, {m['seed_ci'][1]:+.2f}]$", f"$[{cr[0]:+.2f}, {cr[1]:+.2f}]$"]
            else:
                cells += [f"${m['delta']:+.2f}\\;[{m['t_ci'][0]:+.2f}, {m['t_ci'][1]:+.2f}]$",
                          f"${m['dz']:.2f}\\;[{m['dz_ci'][0]:.2f}, {m['dz_ci'][1]:.2f}]$", f"{m['seeds_positive']}/5",
                          p_cell(m["t_p"]), p_cell(m["t_p_holm"]), p_cell(m["signed_rank_p"]),
                          f"{r['mcnemar_favoring_left']}/{r['mcnemar_favoring_right']}"]
            tex.append(" & ".join(cells) + r"\\")
    return tex


def seed_table_rows(summary: dict) -> list[str]:
    """Supplement table of the 50 control runs: test accuracy and macro-F1, selected and executed epochs of each seed, and the
    five-seed mean."""
    tex = []
    for ds_index, ds in enumerate(("cifar10_dvs", "dvs_gesture")):
        if ds_index:
            tex.append("\\midrule")
        for c_index, cond in enumerate(("tau4", "tau8", "psn_frozen_bias", "causal_psn", "psn_kernel_init")):
            e = summary[f"{ds}/{cond}"]
            for metric, seeds, mean, fmt in (("Acc.", "seed_accuracy", "accuracy", "{:.2f}"), ("F1", "seed_macro_f1", "macro_f1", "{:.2f}"),
                                             ("Selected epoch", "seed_selected_epoch", "selected_epoch", "{:d}"),
                                             ("Executed epochs", "seed_executed_epochs", "executed_epochs", "{:d}")):
                first = metric == "Acc."
                tex.append(" & ".join([NAMES[ds] if first and c_index == 0 else "", LABEL[cond] if first else "", metric]
                                      + [fmt.format(v) for v in e[seeds]] + [f"{e[mean]:.2f}" if fmt == "{:.2f}" else f"{e[mean]:.1f}"]) + r"\\")
    return tex


def pooled_holm(families: dict) -> dict:
    """Post hoc sensitivity analysis: the factor and initialization contrasts pooled into one Holm family (the initialization
    family was specified after the DVS-Gesture factor results were known). Uses the same raw paired t p-values."""
    rows = [r for fam in ("psn_factors_macro_f1", "init_macro_f1") for r in families[fam]]
    adj = holm([r["macro_f1"]["t_p"] for r in rows])
    out = [{"dataset": r["dataset"], "left": r["left"], "right": r["right"], "t_p": r["macro_f1"]["t_p"],
            "t_p_holm_own_family": r["macro_f1"]["t_p_holm"], "t_p_holm_pooled": a} for r, a in zip(rows, adj)]
    a1 = [o for o in out if o["left"] == "a1"]
    return {"note": "post hoc; factor (8) and initialization (4) contrasts pooled into one 12-contrast Holm family",
            "contrasts": out, "a1_vs_controls_below_005_own_families": sum(o["t_p_holm_own_family"] < 0.05 for o in a1),
            "a1_vs_controls_below_005_pooled": sum(o["t_p_holm_pooled"] < 0.05 for o in a1), "a1_vs_controls": len(a1)}


def stopping(summary: dict) -> dict:
    """Descriptive: selected epochs and test macro-F1 per seed, and their Pearson correlation within each condition."""
    out = {}
    for key, e in summary.items():
        sel, f1 = np.array(e["seed_selected_epoch"], float), np.array(e["seed_macro_f1"])
        out[key] = {"selected_epochs": e["seed_selected_epoch"], "executed_epochs": e["seed_executed_epochs"],
                    "macro_f1": e["seed_macro_f1"], "pearson_selected_epoch_vs_macro_f1": float(np.corrcoef(sel, f1)[0, 1]),
                    "online_train_accuracy_epoch_20": e["online_train_accuracy_by_epoch"][19]}
    return out


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--preview":
        preview(sys.argv[2])
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--family":
        family_only(sys.argv[2])
        return
    families = {}
    all_families = dict(PROTOCOL["families"])
    if KERNEL_INIT is not None:
        all_families.update(KERNEL_INIT["families"])
    for fam, members in all_families.items():
        rows = [contrast(m["dataset"], m["left"], m["right"]) for m in members]
        adj = holm([r["macro_f1"]["t_p"] for r in rows])
        for r, a in zip(rows, adj):
            r["macro_f1"]["t_p_holm"] = a
        families[fam] = rows
    summary = {f"{ds}/{cond}": summarize(ds, cond) for ds in ("cifar10_dvs", "dvs_gesture") for cond in CONDITIONS}
    add_reference_deltas(summary, ("cifar10_dvs", "dvs_gesture"))
    (EVIDENCE / "analysis_controls.json").write_text(json.dumps({"families": families, "summary": summary,
                                                                 "descriptive_baseline_provenance": list(_PROVENANCE.values())}, indent=1))
    # results table: one row per condition, both datasets; paired mean differences to PSN and to A1
    (EVIDENCE / "tex").mkdir(exist_ok=True)
    (EVIDENCE / "tex" / "kernel_factor_results.tex").write_text("\n".join(results_rows(summary)) + "\n")
    (EVIDENCE / "tex" / "kernel_factor_family.tex").write_text("\n".join(family_table_rows(families)) + "\n")
    (EVIDENCE / "tex" / "kernel_factor_bootstrap.tex").write_text("\n".join(family_table_rows(families, bootstrap=True)) + "\n")
    (EVIDENCE / "tex" / "kernel_factor_contrasts.tex").write_text("\n".join(compact_contrast_rows(families)) + "\n")
    (EVIDENCE / "tex" / "kernel_factor_per_seed.tex").write_text("\n".join(seed_table_rows(summary)) + "\n")
    (EVIDENCE / "controls_pooled_holm.json").write_text(json.dumps(pooled_holm(families), indent=1) + "\n")
    (EVIDENCE / "controls_stopping.json").write_text(json.dumps(stopping(summary), indent=1) + "\n")
    for fam, rows in families.items():
        for r in rows:
            m = r["macro_f1"]
            print(f"{fam:22s} {r['dataset']:11s} {r['left']}-{r['right']}: d={m['delta']:+.2f} tCI=[{m['t_ci'][0]:+.2f},{m['t_ci'][1]:+.2f}] "
                  f"p={m['t_p']:.4f} holm={m['t_p_holm']:.4f} dz={m['dz']:.2f} pos={m['seeds_positive']}/5 SR={m['signed_rank_p']:.4f} "
                  f"McN {r['mcnemar_favoring_left']}/{r['mcnemar_favoring_right']}")
    for k, v in summary.items():
        print(k, f"acc={v['accuracy']:.2f} f1={v['macro_f1']:.2f} sel={v['selected_epoch']:.1f} exec={v['executed_epochs']:.1f} "
              f"maxtrain={v['max_online_train_accuracy']:.1f} train@sel={v['online_train_accuracy_at_selected']:.1f} val@sel={v['validation_accuracy_at_selected']:.1f}")


if __name__ == "__main__":
    main()
