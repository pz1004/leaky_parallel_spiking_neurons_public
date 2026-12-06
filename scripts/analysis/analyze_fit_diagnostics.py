"""Training-fit diagnostics from existing metrics.jsonl logs (CPU). Writes evidence/fit_diagnostics.json/.csv.

Per run: online training accuracy/loss and validation accuracy/macro-F1 at the selected epoch, train-val gap,
selected/executed epochs, epoch-cap censoring; for HARDVS (7 models), VGG-Small T=32 (PSN/A1/A2) and the
60 half-VGG / ResNet-18 architecture runs. Also the bounded-logit cross-entropy floor log(1+(K-1)/e).
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import ARCHITECTURE_RUNS, EVIDENCE, HARDVS_MAIN, NATIVE, SEEDS  # noqa: E402

CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11, "hardvs": 300}
CAP = {"cifar10_dvs": 200, "dvs_gesture": 200, "hardvs": 100}


def run_rows():
    for model in ("lif", "psn", "masked_psn", "sliding_psn", "rpsu", "lpsn_a1_lif_init", "lpsn_a2_soft"):
        for s in SEEDS:
            yield "hardvs", "vgg_small", model, s, HARDVS_MAIN / "hardvs" / model / "T16" / f"seed_{s}"
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for model in ("psn", "lpsn_a1_lif_init", "lpsn_a2_soft"):
            for s in SEEDS:
                yield ds, "vgg_small", model, s, NATIVE / ds / model / "T32" / f"seed_{s}"
                for arch in ("vgg_small_half", "spiking_resnet18"):
                    yield ds, arch, model, s, ARCHITECTURE_RUNS / ds / arch / model / "T32" / f"seed_{s}"


def main() -> None:
    rows = []
    for ds, arch, model, seed, run_dir in run_rows():
        records = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()]
        records = [r for r in records if "train" in r]
        result = json.loads((run_dir / "train_result.json").read_text())
        best = result["best_epoch"]
        sel = next(r for r in records if r["epoch"] == best)
        test = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()]
        clean = next(t for t in test if t.get("condition") == "clean")
        rows.append({
            "dataset": ds, "architecture": arch, "model": model, "seed": seed,
            "selected_epoch": best, "executed_epochs": len(records), "epoch_cap": CAP[ds],
            "hit_epoch_cap": len(records) >= CAP[ds],
            "online_train_accuracy": 100 * sel["train"]["accuracy"], "online_train_loss": sel["train"]["loss"],
            "validation_accuracy": 100 * sel["validation"]["accuracy"], "validation_macro_f1": 100 * sel["validation"]["macro_f1"],
            "validation_loss": sel["validation"]["loss"],
            "train_minus_validation_accuracy": 100 * (sel["train"]["accuracy"] - sel["validation"]["accuracy"]),
            "test_accuracy": 100 * clean["accuracy"], "test_macro_f1": 100 * clean["macro_f1"],
            "best_val_f1_last10_minus_overall": 100 * (max(r["validation"]["macro_f1"] for r in records[-10:]) - max(r["validation"]["macro_f1"] for r in records)),
        })
    summary = {}
    keys = ("online_train_accuracy", "online_train_loss", "validation_accuracy", "validation_macro_f1",
            "train_minus_validation_accuracy", "selected_epoch", "executed_epochs", "test_accuracy", "test_macro_f1")
    groups = sorted({(r["dataset"], r["architecture"], r["model"]) for r in rows})
    for g in groups:
        sel = [r for r in rows if (r["dataset"], r["architecture"], r["model"]) == g]
        entry = {k: st.mean(r[k] for r in sel) for k in keys}
        entry.update({f"{k}_sd": st.stdev(r[k] for r in sel) for k in ("online_train_accuracy", "validation_accuracy", "train_minus_validation_accuracy")})
        entry["cap_hits"] = sum(r["hit_epoch_cap"] for r in sel)
        entry["n"] = len(sel)
        summary["/".join(g)] = entry
    floors = {ds: math.log(1 + (k - 1) / math.e) for ds, k in CLASSES.items()}
    uniform = {ds: math.log(k) for ds, k in CLASSES.items()}
    # A2 - A1 differences per (dataset, architecture)
    contrasts = {}
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for arch in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            a1 = summary[f"{ds}/{arch}/lpsn_a1_lif_init"]; a2 = summary[f"{ds}/{arch}/lpsn_a2_soft"]
            contrasts[f"{ds}/{arch}"] = {"a2_minus_a1_online_train_accuracy": a2["online_train_accuracy"] - a1["online_train_accuracy"],
                                          "a2_minus_a1_test_macro_f1": a2["test_macro_f1"] - a1["test_macro_f1"],
                                          "a2_minus_a1_selected_epoch": a2["selected_epoch"] - a1["selected_epoch"]}
    out = {"bounded_logit_ce_floor_nats": floors, "uniform_prediction_ce_nats": uniform, "summary": summary,
           "a2_minus_a1_by_architecture": contrasts, "rows": rows}
    (EVIDENCE / "fit_diagnostics.json").write_text(json.dumps(out, indent=2))
    with (EVIDENCE / "fit_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"floors": floors, "uniform": uniform}, indent=1))
    for g, e in summary.items():
        if g.startswith("hardvs") or "vgg_small/" in g:
            print(f"{g:40s} train={e['online_train_accuracy']:6.2f} val={e['validation_accuracy']:6.2f} gap={e['train_minus_validation_accuracy']:6.2f} loss={e['online_train_loss']:.3f} sel={e['selected_epoch']:5.1f} exec={e['executed_epochs']:5.1f} cap={e['cap_hits']}/{e['n']} testF1={e['test_macro_f1']:.2f}")
    print(json.dumps(contrasts, indent=1))


if __name__ == "__main__":
    main()
