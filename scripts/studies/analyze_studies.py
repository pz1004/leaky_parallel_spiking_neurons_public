"""Prespecified and descriptive analysis of one frozen study protocol.

Usage: analyze_studies.py --study replication|matched_controls|dvs_lip_hardvs30 [--allow-incomplete]

Reads evidence/protocol_<study>.json, the runs it trains and the reused runs it lists, and writes
evidence/analysis_<study>.json: per-condition test results and fit measures, and per family the prespecified primary
test with Holm adjustment, plus exact signed-rank and paired t p-values, d_z with noncentral-t interval, seed-bootstrap
and t-based intervals, crossed seed x example intervals, per-seed McNemar tests, and the quantities that the protocol's
reporting rule refers to. Test outcomes are read only for dataset blocks whose runs have all been evaluated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE  # noqa: E402
from scripts.common.stats_lib import (clean_record, crossed_example_bootstrap, dz_ci, exact_signed_rank, holm,  # noqa: E402
                                      mcnemar_exact, paired_t, predictions, seed_ci)

CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11, "dvs_lip": 100, "hardvs30": 30}
# Primary test of each family exactly as frozen in the protocols: (statistic, alternative, phrase in the protocol).
PRIMARY = {
    "replication_macro_f1": ("exact", "greater", "exact one-sided Wilcoxon signed-rank"),
    "diagonal_gain_macro_f1": ("t", "two-sided", "two-sided paired t-test"),
    "psn_temporal_lr_macro_f1": ("t", "two-sided", "two-sided paired t-test"),
    "dvs_lip_macro_f1": ("exact", "greater", "exact one-sided Wilcoxon signed-rank"),
    "hardvs30_macro_f1": ("exact", "two-sided", "exact two-sided Wilcoxon signed-rank"),
}
FIT_EPOCHS = (2, 10, 20)


def load_protocol(study: str) -> dict:
    return json.loads((EVIDENCE / f"protocol_{study}.json").read_text())


def run_index(protocol: dict) -> dict:
    index = {}
    for row in protocol["runs"]:
        index[row["condition"], row["dataset"], row["seed"]] = Path(row["run_dir"])
    for row in protocol.get("reused_runs", protocol.get("five_seed_runs", [])):
        index.setdefault((row["name"], row["dataset"], row["seed"]), Path(row["run_dir"]))
    return index


def fit(run_dir: Path) -> dict:
    rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()]
    result = json.loads((run_dir / "train_result.json").read_text())
    config = (run_dir / "config.yml").read_text()
    cap = next(int(line.split(":")[1]) for line in config.splitlines() if line.startswith("epochs:"))
    train = [100 * r["train"]["accuracy"] for r in rows]
    best = result["best_epoch"]
    return {"selected_epoch": best, "executed_epochs": result["executed_epochs"], "cap": cap,
            "cap_hit": result["executed_epochs"] >= cap,
            "online_train_accuracy_at_selected": train[best - 1],
            "validation_accuracy_at_selected": 100 * rows[best - 1]["validation"]["accuracy"],
            "online_train_accuracy_by_epoch": {e: train[e - 1] for e in FIT_EPOCHS if e <= len(train)}}


def condition_summary(dirs: list[Path]) -> dict:
    recs = [clean_record(d) for d in dirs]
    acc = [100 * r["accuracy"] for r in recs]
    f1 = [100 * r["macro_f1"] for r in recs]
    fits = [fit(d) for d in dirs]
    common = [e for e in FIT_EPOCHS if all(e in f["online_train_accuracy_by_epoch"] for f in fits)]
    return {"n": len(dirs), "accuracy": float(np.mean(acc)), "accuracy_seed_ci": seed_ci(acc),
            "macro_f1": float(np.mean(f1)), "macro_f1_seed_ci": seed_ci(f1), "seed_macro_f1": f1, "seed_accuracy": acc,
            "selected_epoch": float(np.mean([f["selected_epoch"] for f in fits])),
            "executed_epochs": [f["executed_epochs"] for f in fits], "cap_hits": sum(f["cap_hit"] for f in fits),
            "online_train_accuracy_at_selected": float(np.mean([f["online_train_accuracy_at_selected"] for f in fits])),
            "validation_accuracy_at_selected": float(np.mean([f["validation_accuracy_at_selected"] for f in fits])),
            "online_train_accuracy_by_epoch": {e: float(np.mean([f["online_train_accuracy_by_epoch"][e] for f in fits]))
                                               for e in common}}


def contrast(index: dict, seeds: list[int], dataset: str, left: str, right: str, statistic: str, alternative: str) -> dict:
    ld = [index[left, dataset, s] for s in seeds]
    rd = [index[right, dataset, s] for s in seeds]
    out = {"dataset": dataset, "left": left, "right": right, "seeds": seeds}
    for key in ("macro_f1", "accuracy"):
        d = np.array([100 * clean_record(a)[key] for a in ld]) - np.array([100 * clean_record(b)[key] for b in rd])
        two = paired_t(d, "two-sided")
        one = paired_t(d, "greater")
        exact = exact_signed_rank(list(d))
        out[key] = {"delta": float(d.mean()), "seed_deltas": d.tolist(), "seed_ci": seed_ci(list(d)), "t_ci": two["t_ci"],
                    "t": two["t"], "t_p_two_sided": two["p"], "t_p_greater": one["p"],
                    "exact_p_two_sided": exact["p_two_sided"], "exact_p_greater": exact["p_greater"],
                    **dz_ci(d), "seeds_positive": int((d > 0).sum()), "seeds_negative": int((d < 0).sum())}
    f = out["macro_f1"]
    f["primary_p"] = {("exact", "greater"): f["exact_p_greater"], ("exact", "two-sided"): f["exact_p_two_sided"],
                      ("t", "two-sided"): f["t_p_two_sided"], ("t", "greater"): f["t_p_greater"]}[statistic, alternative]
    labels, lp, _ = predictions(ld)
    labels2, rp, _ = predictions(rd)
    assert np.array_equal(labels, labels2)
    out["crossed"] = crossed_example_bootstrap(labels, lp, rp, CLASSES[dataset])
    mc = [mcnemar_exact(labels, lp[i], rp[i]) for i in range(len(seeds))]
    out["mcnemar"] = mc
    out["mcnemar_favoring_left"] = sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] > m["right_only_correct"])
    out["mcnemar_favoring_right"] = sum(1 for m in mc if m["p_two_sided"] < 0.05 and m["left_only_correct"] < m["right_only_correct"])
    return out


def complete(protocol: dict, dataset: str) -> bool:
    return all((Path(r["run_dir"]) / "locked_test_metrics.jsonl").exists() for r in protocol["runs"] if r["dataset"] == dataset)


def outcome(study: str, families: dict) -> dict:
    """Quantities the protocol's reporting rule refers to (computed, not interpreted)."""
    sig = lambda c: c["macro_f1"]["holm_p"] < 0.05  # noqa: E731
    out = {}
    for name, contrasts in families.items():
        for c in contrasts:
            out.setdefault(name, {}).setdefault(c["dataset"], []).append(
                {"contrast": f"{c['left']} minus {c['right']}", "delta": c["macro_f1"]["delta"], "holm_p": c["macro_f1"]["holm_p"],
                 "holm_below_0.05": sig(c), "direction": "positive" if c["macro_f1"]["delta"] > 0 else "negative"})
    if study == "replication":
        out["all_four_confirmed"] = all(sig(c) for c in families["replication_macro_f1"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="analyze only the completed dataset blocks")
    parser.add_argument("--protocol", type=Path, help="protocol file (default evidence/protocol_<study>.json)")
    parser.add_argument("--output", type=Path, help="output file (default evidence/analysis_<study>.json)")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text()) if args.protocol else load_protocol(args.study)
    index = run_index(protocol)
    seeds = protocol["seeds"]
    done = [d for d in protocol["datasets"] if complete(protocol, d)]
    if done != protocol["datasets"] and not args.allow_incomplete:
        raise SystemExit(f"incomplete datasets: {sorted(set(protocol['datasets']) - set(done))}")
    conditions = {}
    for dataset in done:
        names = sorted({k[0] for k in index if k[1] == dataset})
        for name in names:
            dirs = [index.get((name, dataset, s)) for s in seeds]
            if all(d is not None and (d / "locked_test_metrics.jsonl").exists() for d in dirs):
                conditions[f"{dataset}/{name}"] = condition_summary(dirs)
    families = {}
    for family, rows in protocol["families"].items():
        statistic, alternative, phrase = PRIMARY[family]
        text = protocol.get("family_tests", {}).get(family, protocol["primary_test"])
        assert phrase in text, (family, phrase, text)
        rows = [r for r in rows if r["dataset"] in done]
        if not rows:
            continue
        cs = [contrast(index, seeds, r["dataset"], r["left"], r["right"], statistic, alternative) for r in rows]
        adjusted = holm([c["macro_f1"]["primary_p"] for c in cs]) if len(rows) == len(protocol["families"][family]) else [None] * len(cs)
        for c, p in zip(cs, adjusted):
            c["macro_f1"]["holm_p"] = p
        families[family] = cs
    complete_families = {k: v for k, v in families.items() if all(c["macro_f1"]["holm_p"] is not None for c in v)}
    result = {"study": args.study, "protocol_hash": protocol["protocol_hash"], "datasets_analyzed": done,
              "primary_tests": {f: PRIMARY[f][:2] for f in families}, "conditions": conditions, "families": families,
              "reporting_rule": protocol["reporting_rule"], "reporting_quantities": outcome(args.study, complete_families)}
    (args.output or EVIDENCE / f"analysis_{args.study}.json").write_text(json.dumps(result, indent=2, default=float))
    for family, cs in families.items():
        print(f"== {family} ({PRIMARY[family][0]}, {PRIMARY[family][1]})")
        for c in cs:
            m = c["macro_f1"]
            holm_p = "n/a" if m["holm_p"] is None else f"{m['holm_p']:.4f}"
            print(f"  {c['dataset']:12s} {c['left']:>12s} - {c['right']:<12s} {m['delta']:+7.2f} "
                  f"t-CI [{m['t_ci'][0]:+.2f},{m['t_ci'][1]:+.2f}] seeds+ {m['seeds_positive']}/{len(c['seeds'])} "
                  f"primary p {m['primary_p']:.4f} Holm {holm_p}")


if __name__ == "__main__":
    main()
