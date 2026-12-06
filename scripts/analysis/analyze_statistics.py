"""Post hoc statistical sensitivity analyses of the prespecified comparisons (CPU). Writes evidence/statistics_*.json/csv.

A. Native temporal lengths (the 18-contrast native family incl. HARDVS): means/CIs, paired deltas, seed counts,
   exact one-sided signed-rank (reproduces the reported family), post hoc one-sided paired t with Holm, d_z with CI,
   crossed seed x example bootstrap of deltas, per-seed exact McNemar, slope of delta vs log2 T.
B. All five prespecified primary families (168 contrasts per metric): post hoc paired t + Holm counts.
C. Architecture (18) and component (12) two-sided families: post hoc two-sided paired t + Holm.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import (AGGREGATES, ARCHITECTURE_RUNS, COMPONENT_RUNS, EVIDENCE, HARDVS_MAIN, MAIN_RUNS,  # noqa: E402
                                  NATIVE, PIPELINE_EVIDENCE, SEEDS)
from scripts.common.stats_lib import (clean_record, condition_records, crossed_example_bootstrap, dz_ci,  # noqa: E402
                                      exact_signed_rank, holm, mcnemar_exact, paired_t, predictions, seed_ci)

CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11, "hardvs": 300}
MODELS = {"psn": "PSN", "lpsn_a1_lif_init": "A1", "lpsn_a2_soft": "A2"}


def run_dir(experiment: str, dataset: str, model: str, T: int, seed: int) -> Path:
    if experiment == "temporal_native":
        return NATIVE / dataset / model / f"T{T}" / f"seed_{seed}"
    if experiment == "hardvs_main":
        return HARDVS_MAIN / "hardvs" / model / f"T{T}" / f"seed_{seed}"
    return MAIN_RUNS / experiment / dataset / model / f"T{T}" / f"seed_{seed}"


def seed_values(experiment, dataset, model, T, condition, severity, metric):
    """Per-seed value (mean over draws); returns dict seed -> {draw -> value}."""
    out = {}
    for s in SEEDS:
        rd = run_dir(experiment, dataset, model, T, s)
        if condition == "clean":
            out[s] = {0: 100 * clean_record(rd)[metric]}
        else:
            recs = condition_records(rd, condition, severity)
            out[s] = {d: 100 * r[metric] for d, r in recs.items()}
    return out


def paired_seed_deltas(left, right):
    deltas = []
    for s in SEEDS:
        draws = sorted(set(left[s]) & set(right[s]))
        if not draws or len(draws) != len(left[s]):
            raise RuntimeError("unpaired draws")
        deltas.append(float(np.mean([left[s][d] - right[s][d] for d in draws])))
    return np.array(deltas)


def part_a() -> dict:
    rows = []
    settings = [(ds, T) for ds in ("cifar10_dvs", "dvs_gesture") for T in (8, 16, 32, 64)] + [("hardvs", 16)]
    for ds, T in settings:
        exp = "hardvs_main" if ds == "hardvs" else "temporal_native"
        means = {}
        for model in MODELS:
            for metric in ("accuracy", "macro_f1"):
                vals = [v[0] for v in seed_values(exp, ds, model, T, "clean", 0.0, metric).values()]
                means[(model, metric)] = (float(np.mean(vals)), seed_ci(vals))
        psn_dirs = [run_dir(exp, ds, "psn", T, s) for s in SEEDS]
        labels, psn_pred, _ = predictions(psn_dirs)
        for model in ("lpsn_a1_lif_init", "lpsn_a2_soft"):
            row = {"dataset": ds, "T": T, "model": MODELS[model]}
            for metric in ("accuracy", "macro_f1"):
                left = seed_values(exp, ds, model, T, "clean", 0.0, metric)
                right = seed_values(exp, ds, "psn", T, "clean", 0.0, metric)
                d = paired_seed_deltas(left, right)
                pt = paired_t(d, "greater")
                w = exact_signed_rank(list(d))
                dz = dz_ci(d)
                row.update({f"{metric}_model_mean": means[(model, metric)][0], f"{metric}_model_ci": means[(model, metric)][1],
                            f"{metric}_psn_mean": means[("psn", metric)][0], f"{metric}_psn_ci": means[("psn", metric)][1],
                            f"{metric}_delta": float(d.mean()), f"{metric}_delta_seed_ci": seed_ci(list(d)),
                            f"{metric}_delta_t_ci": pt["t_ci"], f"{metric}_seeds_positive": int((d > 0).sum()),
                            f"{metric}_wilcoxon_p_greater": w["p_greater"], f"{metric}_t_p_greater": pt["p"],
                            f"{metric}_t": pt["t"], f"{metric}_dz": dz["dz"], f"{metric}_dz_ci": dz["dz_ci"],
                            f"{metric}_seed_deltas": [float(x) for x in d]})
            model_dirs = [run_dir(exp, ds, model, T, s) for s in SEEDS]
            lab2, mpred, _ = predictions(model_dirs)
            assert np.array_equal(labels, lab2)
            boot = crossed_example_bootstrap(labels, mpred, psn_pred, CLASSES[ds])
            row.update({"accuracy_delta_crossed_ci": boot["accuracy_delta_ci"], "macro_f1_delta_crossed_ci": boot["macro_f1_delta_ci"]})
            mc = [mcnemar_exact(labels, mpred[i], psn_pred[i]) for i in range(len(SEEDS))]
            row.update({"mcnemar": mc, "mcnemar_seeds_p_below_0_05_favoring_model": sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] > m["right_only_correct"]),
                        "mcnemar_seeds_p_below_0_05_favoring_psn": sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] < m["right_only_correct"])})
            rows.append(row)
    for metric in ("accuracy", "macro_f1"):
        adj_t = holm([r[f"{metric}_t_p_greater"] for r in rows])
        adj_w = holm([r[f"{metric}_wilcoxon_p_greater"] for r in rows])
        for r, a, b in zip(rows, adj_t, adj_w):
            r[f"{metric}_t_p_holm"] = a
            r[f"{metric}_wilcoxon_p_holm"] = b
    # trend of delta vs log2 T (smaller datasets), seed bootstrap over a shared seed index set
    trends = {}
    rng = np.random.default_rng(20240723)
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for model in ("A1", "A2"):
            sel = sorted([r for r in rows if r["dataset"] == ds and r["model"] == model], key=lambda r: r["T"])
            x = np.log2([r["T"] for r in sel])
            D = np.array([r["macro_f1_seed_deltas"] for r in sel])     # (4, 5)
            slope = float(np.polyfit(x, D.mean(1), 1)[0])
            boots = []
            for _ in range(2000):
                si = rng.integers(5, size=5)
                boots.append(np.polyfit(x, D[:, si].mean(1), 1)[0])
            trends[f"{ds}/{model}"] = {"macro_f1_delta_slope_per_doubling": slope,
                                       "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                                       "delta_by_T": {int(r["T"]): r["macro_f1_delta"] for r in sel}}
        for model in MODELS:
            accs = []
            for T in (8, 16, 32, 64):
                accs.append(float(np.mean([v[0] for v in seed_values("temporal_native", ds, model, T, "clean", 0.0, "accuracy").values()])))
            trends[f"{ds}/{MODELS[model]}_accuracy_by_T"] = dict(zip((8, 16, 32, 64), accs))
    return {"rows": rows, "trends": trends}


def part_b() -> dict:
    paired = list(csv.DictReader((AGGREGATES / "results_paired.csv").open()))
    out_rows = []
    for r in paired:
        exp, ds, model, T = r["experiment_id"], r["dataset"], r["model"], int(r["time_steps"])
        cond, sev = r["condition"], float(r["severity"])
        rec = {"family": r["test_family"], "experiment_id": exp, "dataset": ds, "model": model, "T": T,
               "condition": cond, "severity": sev}
        for metric in ("accuracy", "macro_f1"):
            left = seed_values(exp, ds, model, T, cond, sev, metric)
            right = seed_values(exp, ds, "psn", T, cond, sev, metric)
            d = paired_seed_deltas(left, right)
            pt = paired_t(d, "greater")
            w = exact_signed_rank(list(d))
            dz = dz_ci(d)
            rec.update({f"{metric}_delta": float(d.mean()), f"{metric}_t_p_greater": pt["p"], f"{metric}_dz": dz["dz"],
                        f"{metric}_wilcoxon_p_greater": w["p_greater"],
                        f"{metric}_wilcoxon_matches_reported": math.isclose(w["p_greater"], float(r[f"{metric}_delta_wilcoxon_p_greater_raw"]), abs_tol=1e-9),
                        f"{metric}_delta_matches_reported": math.isclose(float(d.mean()), 100 * float(r[f"{metric}_delta_mean"]), abs_tol=1e-6)})
        out_rows.append(rec)
    families = sorted({r["family"] for r in out_rows})
    summary = {}
    for metric in ("accuracy", "macro_f1"):
        for fam in families:
            idx = [i for i, r in enumerate(out_rows) if r["family"] == fam]
            adj = holm([out_rows[i][f"{metric}_t_p_greater"] for i in idx])
            for i, a in zip(idx, adj):
                out_rows[i][f"{metric}_t_p_holm"] = a
            sel = [out_rows[i] for i in idx]
            summary[f"{fam}/{metric}"] = {
                "contrasts": len(sel),
                "t_holm_below_0_05": sum(1 for x in sel if x[f"{metric}_t_p_holm"] < 0.05),
                "positive_mean_delta": sum(1 for x in sel if x[f"{metric}_delta"] > 0),
                "dz_range": [min(x[f"{metric}_dz"] for x in sel), max(x[f"{metric}_dz"] for x in sel)],
                "wilcoxon_reproduced": all(x[f"{metric}_wilcoxon_matches_reported"] for x in sel),
                "delta_reproduced": all(x[f"{metric}_delta_matches_reported"] for x in sel)}
    return {"rows": out_rows, "summary": summary}


def part_c() -> dict:
    protocol = json.loads((PIPELINE_EVIDENCE / "protocol.json").read_text())
    rows = []
    for c in protocol["contrasts"]:
        ds, arch, left, right, fam = c["dataset"], c["architecture"], c["left"], c["right"], c["family"]

        def rd(model, seed):
            if arch == "vgg_small" and model in MODELS:
                return NATIVE / ds / model / "T32" / f"seed_{seed}"
            if fam.startswith("architecture"):
                return ARCHITECTURE_RUNS / ds / arch / model / "T32" / f"seed_{seed}"
            return COMPONENT_RUNS / ds / model / "T32" / f"seed_{seed}"
        rec = {"family": fam, "dataset": ds, "architecture": arch, "left": left, "right": right}
        for metric in ("macro_f1", "accuracy"):
            d = np.array([100 * (clean_record(rd(left, s))[metric] - clean_record(rd(right, s))[metric]) for s in SEEDS])
            pt = paired_t(d, "two-sided")
            dz = dz_ci(d)
            w = exact_signed_rank(list(d))
            rec.update({f"{metric}_delta": float(d.mean()), f"{metric}_t_p_two_sided": pt["p"], f"{metric}_t_ci": pt["t_ci"],
                        f"{metric}_dz": dz["dz"], f"{metric}_dz_ci": dz["dz_ci"], f"{metric}_wilcoxon_p_two_sided": w["p_two_sided"],
                        f"{metric}_seed_ci": seed_ci(list(d))})
        rows.append(rec)
    summary = {}
    for fam in sorted({r["family"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["family"] == fam]
        adj = holm([rows[i]["macro_f1_t_p_two_sided"] for i in idx])
        for i, a in zip(idx, adj):
            rows[i]["macro_f1_t_p_holm"] = a
        summary[fam] = {"contrasts": len(idx), "t_holm_below_0_05": sum(1 for i in idx if rows[i]["macro_f1_t_p_holm"] < 0.05),
                        "significant": [f"{rows[i]['dataset']}/{rows[i]['architecture']}/{rows[i]['left']}-{rows[i]['right']}"
                                        for i in idx if rows[i]["macro_f1_t_p_holm"] < 0.05]}
    return {"rows": rows, "summary": summary}


def minimum_seeds() -> dict:
    out = {}
    for m in (4, 6, 8, 12, 14, 18, 72):
        one = next(n for n in range(2, 40) if 2.0 ** -n <= 0.05 / m)
        two = next(n for n in range(2, 40) if 2.0 ** (1 - n) <= 0.05 / m)
        out[str(m)] = {"one_sided": one, "two_sided": two}
    return out


def main() -> None:
    a = part_a()
    (EVIDENCE / "statistics_native.json").write_text(json.dumps(a, indent=2))
    b = part_b()
    (EVIDENCE / "statistics_primary_families.json").write_text(json.dumps(b, indent=2))
    c = part_c()
    (EVIDENCE / "statistics_architecture_families.json").write_text(json.dumps(c, indent=2))
    (EVIDENCE / "statistics_minimum_seeds.json").write_text(json.dumps(minimum_seeds(), indent=2))
    for r in a["rows"]:
        print(f"{r['dataset']:11s} T{r['T']:<2d} {r['model']} F1 d={r['macro_f1_delta']:6.2f} seedCI=[{r['macro_f1_delta_seed_ci'][0]:6.2f},{r['macro_f1_delta_seed_ci'][1]:6.2f}] "
              f"crossedCI=[{r['macro_f1_delta_crossed_ci'][0]:6.2f},{r['macro_f1_delta_crossed_ci'][1]:6.2f}] pos={r['macro_f1_seeds_positive']}/5 "
              f"W_holm={r['macro_f1_wilcoxon_p_holm']:.4f} t_holm={r['macro_f1_t_p_holm']:.4f} dz={r['macro_f1_dz']:.2f} "
              f"McN+={r['mcnemar_seeds_p_below_0_05_favoring_model']} McN-={r['mcnemar_seeds_p_below_0_05_favoring_psn']}")
    print(json.dumps(a["trends"], indent=1))
    print(json.dumps(b["summary"], indent=1))
    print(json.dumps(c["summary"], indent=1))
    print(json.dumps(minimum_seeds()))


if __name__ == "__main__":
    main()
