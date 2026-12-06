"""CSV tables of the five-seed main study that the Supplementary Material reports (CPU).

Usage: summarize_main_study.py [--aggregates DIR] [--runs DIR] [--manifests DIR] [--output DIR]

Reads
  <aggregates>/results.csv, results_training.csv, results_paired.csv, results_classwise.csv,
      results_confusion_long.csv and results.manifest.json (written by experiments.cli analyze), and
      benchmark_summary.csv, temporal_influence_summary.csv, temporal_horizon_summary.csv and
      dataset_split_characteristics.csv (written by scripts/main_study/aggregate_diagnostics.py);
  <runs>/<dataset>/<model>/T32/seed_<seed>/train_result.json and metrics.jsonl of the 30 clean T=32 runs of PSN,
      A1 and A2 on CIFAR10-DVS and DVS-Gesture, because the aggregates do not export the validation-trajectory
      measures; each train_result.json must carry the SHA-256 that results.manifest.json records for it;
  <manifests>/hardvs.json, the frozen HARDVS split manifest.

Writes to --output, values at full precision (the Supplementary Material prints fewer digits):
  t32_locked_metrics.csv                table of descriptive class metrics and output firing fraction at T=32
  native_temporal_scaling.csv           figure of test accuracy and macro-F1 at the four native lengths
  matched_density_sparsity.csv          figures of matched-retraining accuracy and macro-F1 on CIFAR10-DVS
  paired_signed_rank_tests.csv          all 168 contrasts against PSN; the clean T=32 rows of A1 and A2 form the
                                        table of paired comparisons against PSN at T=32
  convergence_per_seed.csv              validation-trajectory measures of each of the 30 runs (input of the next file)
  convergence_summary.csv               table of validation convergence diagnostics at T=32
  hardvs_recall_distribution.csv        table and figure of the HARDVS class-recall distribution at T=16
  hardvs_dominant_confusions.csv        ten largest off-diagonal HARDVS confusions per model; the first of each
                                        model forms the table of dominant confusions
  hardvs_class_imbalance.csv            correlations of class support with correct predictions and with recall,
  hardvs_support_payoff.csv             commonest-to-rarest quartile ratios of class support and correct predictions,
  hardvs_split_proportionality.csv      and the correlation of training and test class supports: the statistics
                                        quoted with the HARDVS class-wise results
  fixed_forward_benchmarks.csv          zero-input forward benchmark; its temporal_native T=32 rows form the table
                                        of that benchmark
  input_gradient_influence.csv          figure of per-timestep input-gradient influence at T=32
  input_gradient_effective_horizon.csv  table of the 90% effective horizons of that influence
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import AGGREGATES, MAIN_STUDY_TABLES, MANIFESTS, NATIVE, REPOSITORY  # noqa: E402

MODELS = ("psn", "lpsn_a1_lif_init", "lpsn_a2_soft")
MODEL_LABELS = {
    "lif": "LIF",
    "psn": "PSN",
    "masked_psn": "Masked PSN",
    "sliding_psn": "Sliding PSN",
    "rpsu": "RPSU",
    "lpsn_a1_lif_init": "LP-SN A1",
    "lpsn_a2_soft": "LP-SN A2",
}
DATASET_LABELS = {
    "cifar10_dvs": "CIFAR10-DVS",
    "dvs_gesture": "DVS-Gesture",
    "hardvs": "HARDVS",
}
# Datasets of the native-length sweep and of the T=32 study. HARDVS was run at T=16
# only and enters through its comparator and class-wise tables.
HEADLINE_DATASETS = ("cifar10_dvs", "dvs_gesture")
DENSITY_CONDITIONS = (
    "event_thin",
    "event_thin_renorm",
    "amplitude_scale",
    "temporal_sparse",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty evidence table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def finite(value: str | float | int) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite aggregate value: {value!r}")
    return result


def validate_hashed_json(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    claimed = payload.pop("manifest_hash", None)
    observed = stable_hash(payload)
    if claimed != observed:
        raise RuntimeError(
            f"manifest hash mismatch for {path}: claimed {claimed}, observed {observed}"
        )
    payload["manifest_hash"] = claimed
    return payload


def select_one(rows: Iterable[dict[str, str]], **criteria: Any) -> dict[str, str]:
    selected = [
        row
        for row in rows
        if all(str(row.get(key)) == str(value) for key, value in criteria.items())
    ]
    if len(selected) != 1:
        raise RuntimeError(f"selection {criteria} returned {len(selected)} rows")
    return selected[0]


def evidence_status(
    *, experiment_id: str, model: str, condition: str, severity: float
) -> str:
    """Label declared or diagnostic deterministic identities consistently."""

    deterministic_identity = (
        (
            experiment_id.startswith("density_sparsity")
            and condition in DENSITY_CONDITIONS
            and math.isclose(severity, 1.0)
        )
        or (
            experiment_id == "hardvs_main"
            and model in MODELS
            and condition == "clean"
        )
        or (
            experiment_id == "temporal_native"
            and condition in {"causal_prefix", "temporal_sparse"}
            and math.isclose(severity, 1.0)
        )
    )
    return (
        "deterministic_identity_not_independent_evidence"
        if deterministic_identity
        else "independent_physical_runs"
    )


def pooled_metrics(
    confusion_rows: Sequence[dict[str, str]],
    *,
    experiment_id: str,
    dataset: str,
    model: str,
    time_steps: int,
) -> dict[str, float]:
    selected = [
        row
        for row in confusion_rows
        if row["experiment_id"] == experiment_id
        and row["dataset"] == dataset
        and row["model"] == model
        and int(row["time_steps"]) == time_steps
    ]
    if not selected:
        raise RuntimeError(
            f"missing pooled confusion for {experiment_id}/{dataset}/{model}/T{time_steps}"
        )
    class_count = max(
        max(int(row["true_class"]), int(row["predicted_class"])) for row in selected
    ) + 1
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for row in selected:
        matrix[int(row["true_class"]), int(row["predicted_class"])] += int(
            row["count"]
        )
    diagonal = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    precision = np.divide(
        diagonal, predicted, out=np.zeros_like(diagonal), where=predicted > 0
    )
    recall = np.divide(
        diagonal, support, out=np.zeros_like(diagonal), where=support > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(diagonal),
        where=(precision + recall) > 0,
    )
    return {
        "pooled_accuracy": float(diagonal.sum() / matrix.sum()),
        "pooled_macro_precision": float(precision.mean()),
        "pooled_macro_recall": float(recall.mean()),
        "pooled_macro_f1": float(f1.mean()),
        "pooled_balanced_accuracy": float(recall.mean()),
    }


def build_convergence_aggregate(
    aggregate_manifest: dict[str, Any], runs: Path, output: Path
) -> list[dict[str, Any]]:
    declared_training = {
        str(row["path"]): str(row["sha256"])
        for row in aggregate_manifest.get("source_files", [])
        if str(row.get("path", "")).endswith("train_result.json")
    }
    # The aggregate manifest records each run file by its path relative to the repository.
    recorded_root = runs.relative_to(REPOSITORY) if runs.is_relative_to(REPOSITORY) else runs
    rows: list[dict[str, Any]] = []
    for result_path in sorted(runs.glob("*/**/T32/seed_*/train_result.json")):
        result = read_json(result_path)
        if result.get("condition", {}).get("name") != "clean":
            continue
        if result.get("dataset") not in DATASET_LABELS or result.get("model") not in MODELS:
            continue
        relative_result = str(recorded_root / result_path.relative_to(runs))
        claimed_hash = declared_training.get(relative_result)
        observed_hash = file_sha256(result_path)
        if claimed_hash != observed_hash:
            raise RuntimeError(
                f"convergence train_result not covered by aggregate manifest: {relative_result}"
            )
        metrics_path = result_path.with_name("metrics.jsonl")
        metrics = read_jsonl(metrics_path)
        executed = int(result["executed_epochs"])
        selected_epoch = int(result["best_epoch"])
        if len(metrics) != executed:
            raise RuntimeError(f"epoch history length mismatch: {metrics_path}")
        epochs = [int(row["epoch"]) for row in metrics]
        if epochs != list(range(1, executed + 1)):
            raise RuntimeError(f"non-contiguous epoch history: {metrics_path}")
        validation_f1 = np.asarray(
            [float(row["validation"]["macro_f1"]) for row in metrics],
            dtype=np.float64,
        )
        maximum = float(validation_f1.max())
        within = np.flatnonzero(validation_f1 >= maximum - 0.01 - 1e-15)
        if not len(within):
            raise RuntimeError(f"no within-one-point epoch: {metrics_path}")
        tail = validation_f1[-min(5, len(validation_f1)) :]
        rows.append(
            {
                "dataset": result["dataset"],
                "model": result["model"],
                "seed": int(result["seed"]),
                "selected_epoch": selected_epoch,
                "first_within_one_macro_f1_point_epoch": int(within[0]) + 1,
                "executed_epochs": executed,
                "run_max_validation_macro_f1": maximum,
                "tail_validation_macro_f1_std": (
                    float(tail.std(ddof=1)) if len(tail) > 1 else 0.0
                ),
                "tail_epochs": int(len(tail)),
                "deterministic_identity": False,
            }
        )
    if len(rows) != 30:
        raise RuntimeError(f"convergence selection has {len(rows)} rows, expected 30")
    write_csv(output, rows)
    return rows


def t32_table(
    results: Sequence[dict[str, str]],
    training: Sequence[dict[str, str]],
    confusion: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for dataset in HEADLINE_DATASETS:
        for model in MODELS:
            row = select_one(
                results,
                experiment_id="temporal_native",
                dataset=dataset,
                model=model,
                time_steps=32,
                condition="clean",
                severity=0.0,
            )
            train = select_one(
                training,
                experiment_id="temporal_native",
                dataset=dataset,
                model=model,
                time_steps=32,
                condition="clean",
                severity=0.0,
            )
            pooled = pooled_metrics(
                confusion,
                experiment_id="temporal_native",
                dataset=dataset,
                model=model,
                time_steps=32,
            )
            rendered = {
                "dataset": DATASET_LABELS[dataset],
                "model": MODEL_LABELS[model],
                "n_seeds": int(row["n_seeds"]),
                "accuracy_percent": 100 * finite(row["accuracy_mean"]),
                "accuracy_ci_low_percent": 100 * finite(row["accuracy_ci_low"]),
                "accuracy_ci_high_percent": 100 * finite(row["accuracy_ci_high"]),
                "macro_f1_percent": 100 * finite(row["macro_f1_mean"]),
                "macro_f1_ci_low_percent": 100 * finite(row["macro_f1_ci_low"]),
                "macro_f1_ci_high_percent": 100 * finite(row["macro_f1_ci_high"]),
                "pooled_macro_precision_percent": 100
                * pooled["pooled_macro_precision"],
                "pooled_macro_recall_percent": 100 * pooled["pooled_macro_recall"],
                "pooled_macro_f1_percent": 100 * pooled["pooled_macro_f1"],
                "pooled_balanced_accuracy_percent": 100
                * pooled["pooled_balanced_accuracy"],
                "output_firing_percent": 100 * finite(row["firing_rate_mean"]),
                "output_firing_ci_low_percent": 100
                * finite(row["firing_rate_ci_low"]),
                "output_firing_ci_high_percent": 100
                * finite(row["firing_rate_ci_high"]),
                "parameter_count": int(train["parameter_count"]),
            }
            output.append(rendered)
    return output


def native_temporal_table(results: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for dataset in HEADLINE_DATASETS:
        for model in MODELS:
            for time_steps in (8, 16, 32, 64):
                row = select_one(
                    results,
                    experiment_id="temporal_native",
                    dataset=dataset,
                    model=model,
                    time_steps=time_steps,
                    condition="clean",
                    severity=0.0,
                )
                rendered = {
                    "dataset": DATASET_LABELS[dataset],
                    "dataset_key": dataset,
                    "model": MODEL_LABELS[model],
                    "model_key": model,
                    "time_steps": time_steps,
                    "accuracy_percent": 100 * finite(row["accuracy_mean"]),
                    "accuracy_ci_low_percent": 100 * finite(row["accuracy_ci_low"]),
                    "accuracy_ci_high_percent": 100 * finite(row["accuracy_ci_high"]),
                    "macro_f1_percent": 100 * finite(row["macro_f1_mean"]),
                    "macro_f1_ci_low_percent": 100 * finite(row["macro_f1_ci_low"]),
                    "macro_f1_ci_high_percent": 100 * finite(row["macro_f1_ci_high"]),
                }
                output.append(rendered)
    return output


def density_table(results: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in results:
        condition = row["condition"]
        if condition not in DENSITY_CONDITIONS:
            continue
        # The condition name alone does not identify matched retraining: the
        # `temporal_sparsity_draws` diagnostic grid also emits `temporal_sparse`,
        # as post-training corruption of the `temporal_native` T=32 checkpoints.
        # Matched retraining is the `density_sparsity_*` study, whose models were
        # retrained under the manipulation; select on that.
        if not row["experiment_id"].startswith("density_sparsity"):
            continue
        dataset = row["dataset"]
        model = row["model"]
        if dataset not in {"cifar10_dvs", "hardvs"} or model not in MODELS:
            continue
        severity = finite(row["severity"])
        status = evidence_status(
            experiment_id=row["experiment_id"],
            model=model,
            condition=condition,
            severity=severity,
        )
        identity = status == "deterministic_identity_not_independent_evidence"
        rendered = {
            "dataset": DATASET_LABELS[dataset],
            "dataset_key": dataset,
            "model": MODEL_LABELS[model],
            "model_key": model,
            "condition": condition,
            "severity": severity,
            "accuracy_percent": 100 * finite(row["accuracy_mean"]),
            "accuracy_ci_low_percent": 100 * finite(row["accuracy_ci_low"]),
            "accuracy_ci_high_percent": 100 * finite(row["accuracy_ci_high"]),
            "macro_f1_percent": 100 * finite(row["macro_f1_mean"]),
            "macro_f1_ci_low_percent": 100 * finite(row["macro_f1_ci_low"]),
            "macro_f1_ci_high_percent": 100 * finite(row["macro_f1_ci_high"]),
            "deterministic_identity": identity,
        }
        output.append(rendered)
    expected = 1 * 3 * 4 * 4  # CIFAR-10-DVS only
    if len(output) != expected:
        raise RuntimeError(f"density table has {len(output)} rows, expected {expected}")
    return sorted(
        output,
        key=lambda row: (
            row["dataset_key"],
            row["condition"],
            row["model_key"],
            row["severity"],
        ),
    )


def paired_table(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        severity = finite(row["severity"])
        status = evidence_status(
            experiment_id=row["experiment_id"],
            model=row["model"],
            condition=row["condition"],
            severity=severity,
        )
        rendered: dict[str, Any] = {
            "test_family": row["test_family"],
            "experiment_id": row["experiment_id"],
            "dataset": row["dataset"],
            "model": row["model"],
            "time_steps": int(row["time_steps"]),
            "condition": row["condition"],
            "severity": severity,
            "matched_pairs": int(row["matched_pairs"]),
            "n_seeds": int(row["n_seeds"]),
            "n_draws": int(row["n_draws"]),
            "evidence_status": status,
        }
        for metric in ("accuracy_delta", "macro_f1_delta"):
            for field in (
                "mean",
                "ci_low",
                "ci_high",
                "wilcoxon_p_greater_raw",
                "wilcoxon_p_greater_holm",
                "wilcoxon_p_two_sided_raw",
                "wilcoxon_p_two_sided_holm",
            ):
                key = f"{metric}_{field}"
                rendered[key] = finite(row[key])
        output.append(rendered)
    if len(output) != 168:
        raise RuntimeError(f"paired table has {len(output)} rows, expected 168")
    return output


def convergence_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["model"])].append(row)
    output: list[dict[str, Any]] = []
    for (dataset, model), selected in sorted(grouped.items()):
        if len(selected) != 5:
            raise RuntimeError(f"convergence group {(dataset, model)} has {len(selected)} seeds")
        result: dict[str, Any] = {
            "dataset": DATASET_LABELS[dataset],
            "model": MODEL_LABELS[model],
            "n_seeds": 5,
        }
        for metric in (
            "selected_epoch",
            "first_within_one_macro_f1_point_epoch",
            "executed_epochs",
            "tail_validation_macro_f1_std",
        ):
            values = np.asarray([float(row[metric]) for row in selected])
            result[f"{metric}_mean"] = float(values.mean())
            result[f"{metric}_std"] = float(values.std(ddof=1))
        output.append(result)
    if len(output) != 6:
        raise RuntimeError(f"convergence summary has {len(output)} groups, expected 6")
    return output


def hardvs_class_summary(
    classwise: Sequence[dict[str, str]],
    confusion: Sequence[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recalls: list[dict[str, Any]] = []
    dominant: list[dict[str, Any]] = []
    models = (
        "lif",
        "psn",
        "masked_psn",
        "sliding_psn",
        "rpsu",
        "lpsn_a1_lif_init",
        "lpsn_a2_soft",
    )
    for model in models:
        status = evidence_status(
            experiment_id="hardvs_main",
            model=model,
            condition="clean",
            severity=0.0,
        )
        selected = [
            row
            for row in classwise
            if row["experiment_id"] == "hardvs_main"
            and row["dataset"] == "hardvs"
            and row["model"] == model
            and int(row["time_steps"]) == 16
            and row["condition"] == "clean"
        ]
        if len(selected) != 300:
            raise RuntimeError(f"HARDVS {model} recall rows={len(selected)}, expected 300")
        values = np.asarray([finite(row["recall"]) for row in selected])
        summary = {
            "model": MODEL_LABELS[model],
            "model_key": model,
            "classes": len(values),
            "recall_min": float(values.min()),
            "recall_q1": float(np.quantile(values, 0.25)),
            "recall_median": float(np.median(values)),
            "recall_q3": float(np.quantile(values, 0.75)),
            "recall_max": float(values.max()),
            "recall_mean": float(values.mean()),
            "zero_recall_classes": int(np.sum(values == 0)),
            "evidence_status": status,
        }
        recalls.append(summary)

        confusion_selected = [
            row
            for row in confusion
            if row["experiment_id"] == "hardvs_main"
            and row["dataset"] == "hardvs"
            and row["model"] == model
            and int(row["time_steps"]) == 16
            and int(row["true_class"]) != int(row["predicted_class"])
        ]
        top = sorted(confusion_selected, key=lambda row: int(row["count"]), reverse=True)[:10]
        for rank, row in enumerate(top, start=1):
            rendered_confusion = {
                "model": MODEL_LABELS[model],
                "model_key": model,
                "rank": rank,
                "true_class": int(row["true_class"]),
                "predicted_class": int(row["predicted_class"]),
                "count": int(row["count"]),
                "true_class_support": int(row["true_class_support"]),
                "row_normalized_fraction": finite(row["row_normalized_fraction"]),
                "evidence_status": status,
            }
            dominant.append(rendered_confusion)
    return recalls, dominant


def benchmark_table(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    if len(rows) != 31:
        raise RuntimeError(f"benchmark summary groups={len(rows)}, expected 31")
    output: list[dict[str, Any]] = []
    for row in rows:
        rendered: dict[str, Any] = {
            "experiment_id": row["experiment_id"],
            "dataset": DATASET_LABELS[row["dataset"]],
            "dataset_key": row["dataset"],
            "model": MODEL_LABELS[row["model"]],
            "model_key": row["model"],
            "time_steps": int(row["time_steps"]),
            "n_seeds": int(row["n_seeds"]),
        }
        for metric in (
            "latency_ms_per_batch",
            "throughput_samples_per_second",
            "peak_cuda_memory_mb",
        ):
            rendered[f"{metric}_mean"] = finite(row[f"{metric}_mean"])
            rendered[f"{metric}_ci_low"] = finite(row[f"{metric}_ci_low"])
            rendered[f"{metric}_ci_high"] = finite(row[f"{metric}_ci_high"])
        output.append(rendered)
    return output


def influence_table(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    # The influence summary is aggregated per (dataset, model) x timestep, i.e.
    # 6 x 32, not once per configuration; the 30 diagnostic configurations are
    # pooled over their five seeds.
    if len(rows) != 6 * 32:
        raise RuntimeError(f"influence summary rows={len(rows)}, expected {6 * 32}")
    output: list[dict[str, Any]] = []
    for row in rows:
        rendered = {
            "experiment_id": row["experiment_id"],
            "dataset": DATASET_LABELS[row["dataset"]],
            "dataset_key": row["dataset"],
            "model": MODEL_LABELS[row["model"]],
            "model_key": row["model"],
            "time_steps": int(row["time_steps"]),
            "timestep": int(row["timestep"]),
            "normalized_influence_mean": finite(row["normalized_influence_mean"]),
            "normalized_influence_ci_low": finite(row["normalized_influence_ci_low"]),
            "normalized_influence_ci_high": finite(row["normalized_influence_ci_high"]),
        }
        output.append(rendered)
    return output


def influence_horizon_table(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    if len(rows) != 6:
        raise RuntimeError(f"influence horizon groups={len(rows)}, expected 6")
    output: list[dict[str, Any]] = []
    for row in rows:
        rendered = {
            "experiment_id": row["experiment_id"],
            "dataset": DATASET_LABELS[row["dataset"]],
            "dataset_key": row["dataset"],
            "model": MODEL_LABELS[row["model"]],
            "model_key": row["model"],
            "time_steps": int(row["time_steps"]),
            "n_seeds": int(row["n_seeds"]),
            "effective_horizon_90_percent_mean": finite(
                row["effective_horizon_90_percent_mean"]
            ),
            "effective_horizon_90_percent_ci_low": finite(
                row["effective_horizon_90_percent_ci_low"]
            ),
            "effective_horizon_90_percent_ci_high": finite(
                row["effective_horizon_90_percent_ci_high"]
            ),
        }
        output.append(rendered)
    return output


def hardvs_imbalance_summary(classwise: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Relate class frequency to per-class recall on HARDVS.

    Recall is negatively correlated with support for every model, but recall is
    correct/support and the numerator is close to flat in support, so that
    correlation follows almost arithmetically.  The numerator correlation is
    reported beside it; `hardvs_support_payoff_summary` gives the quantity that
    carries the result.
    """

    rows: list[dict[str, Any]] = []
    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row in classwise:
        if row["dataset"] != "hardvs" or row["experiment_id"] != "hardvs_main":
            continue
        if row["condition"] != "clean":
            continue
        grouped[row["model"]].append(
            (float(row["support"]), float(row["recall"]), float(row["correct"]))
        )
    if not grouped:
        raise RuntimeError("no HARDVS class-wise rows to summarize")

    for model in sorted(grouped):
        triples = sorted(grouped[model])
        support = np.asarray([value for value, _, _ in triples], dtype=float)
        recall = np.asarray([value for _, value, _ in triples], dtype=float)
        if support.std() == 0.0 or recall.std() == 0.0:
            raise RuntimeError(f"degenerate support/recall spread for {model}")
        correlation = float(np.corrcoef(support, recall)[0, 1])
        # Recall is correct/support, so a numerator uncorrelated with the
        # denominator makes the ratio negative in support almost mechanically.
        # Report the numerator correlation too, or the recall correlation reads
        # as a finding about rare classes when it is an artifact of near-chance
        # accuracy.
        correct = np.asarray([value for _, _, value in triples], dtype=float)
        numerator_correlation = float(np.corrcoef(support, correct)[0, 1])
        # Quartiles, not tertiles: thirty-two classes share the support on the
        # lower tertile boundary, so a tertile split would be decided by the
        # tie-break.  Both quartile boundaries are single classes.  See
        # `hardvs_support_payoff_summary`, which groups the same classes the
        # same way so the two summaries describe one partition.
        quartile = len(triples) // 4
        if quartile < 1:
            raise RuntimeError(f"too few classes to form quartiles for {model}")
        if (
            support[quartile - 1] == support[quartile]
            or support[-quartile] == support[-quartile - 1]
        ):
            raise RuntimeError(f"quartile boundary support is tied for {model}")
        rarest = float(recall[:quartile].mean())
        commonest = float(recall[-quartile:].mean())
        for metric, value, unit in (
            ("support_correct_pearson_r", numerator_correlation, "correlation"),
            ("support_recall_pearson_r", correlation, "correlation"),
            ("rarest_quartile_mean_recall", rarest, "fraction"),
            ("commonest_quartile_mean_recall", commonest, "fraction"),
        ):
            rows.append({"model": model, "metric": metric, "value": value, "unit": unit})
    return rows


def hardvs_support_payoff_summary(classwise: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Ask what extra class support actually buys on HARDVS.

    `hardvs_imbalance_summary` establishes that the per-class count of correct
    predictions is close to uncorrelated with class support.  Stated that way it
    reads as an absence of any frequency effect, which is the opposite of what it
    is.  Under uniform per-class recall the correct count would rise in exact
    proportion to support, so the informative comparison is between the support
    ratio of the commonest and rarest quartiles and the correct-count ratio over
    the same two groups: the first is how much more data the commoner classes
    hold, the second is how much more of it comes back.

    Quartiles rather than tertiles, because the grouping must not depend on the
    quantity being measured.  Thirty-two of the three hundred classes share the
    support that falls on the lower tertile boundary, so a tertile split has to
    break a tie, and sorting `(support, correct)` breaks it by the outcome: the
    worst-performing tied classes land in the rarest group and inflate the ratio
    by about a sixth.  Both quartile boundaries are single classes, so the split
    is determined by support alone.  The assertion below fails if that ever stops
    being true rather than silently reintroducing the tie.
    """

    rows: list[dict[str, Any]] = []
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in classwise:
        if row["dataset"] != "hardvs" or row["experiment_id"] != "hardvs_main":
            continue
        if row["condition"] != "clean":
            continue
        grouped[row["model"]].append((float(row["support"]), float(row["correct"])))
    if not grouped:
        raise RuntimeError("no HARDVS class-wise rows to summarize")

    support_ratios: set[float] = set()
    for model in sorted(grouped):
        pairs = sorted(grouped[model])
        quartile = len(pairs) // 4
        if quartile < 1:
            raise RuntimeError(f"too few classes to form quartiles for {model}")
        supports = [value for value, _ in pairs]
        if (
            supports[quartile - 1] == supports[quartile]
            or supports[-quartile] == supports[-quartile - 1]
        ):
            raise RuntimeError(
                f"quartile boundary support is tied for {model}, so the split "
                "would depend on the tie-break rather than on support alone"
            )
        rarest_support = sum(value for value, _ in pairs[:quartile]) / quartile
        commonest_support = sum(value for value, _ in pairs[-quartile:]) / quartile
        rarest_correct = sum(value for _, value in pairs[:quartile]) / quartile
        commonest_correct = sum(value for _, value in pairs[-quartile:]) / quartile
        if rarest_support <= 0.0 or rarest_correct <= 0.0:
            raise RuntimeError(f"degenerate rarest quartile for {model}")
        support_ratios.add(round(commonest_support / rarest_support, 9))
        rows.append(
            {
                "model": model,
                "metric": "commonest_to_rarest_correct_ratio",
                "value": commonest_correct / rarest_correct,
                "unit": "ratio",
            }
        )
    # The split is fixed, so every model sees the same supports; if that ever
    # stops being true the ratio below would be reported for whichever model
    # happened to be last, so assert it rather than trust it.
    if len(support_ratios) != 1:
        raise RuntimeError(f"support quartile ratio is not model-invariant: {support_ratios}")
    support_ratio = support_ratios.pop()
    rows.append(
        {
            "model": "all",
            "metric": "commonest_to_rarest_support_ratio",
            "value": support_ratio,
            "unit": "ratio",
        }
    )
    return rows


def hardvs_split_proportionality(
    dataset_splits: Sequence[dict[str, str]], path: Path
) -> list[dict[str, Any]]:
    """Measure how closely the frozen HARDVS splits share one class profile.

    `hardvs_support_payoff_summary` compares what the commoner classes hold in
    the locked-test split against what comes back from them, and the conclusion
    drawn from it -- that the extra data a common class carries buys it little
    -- is about *training* data.  That step is only licensed if the training
    split is imbalanced the same way the locked-test split is.

    It is not licensed by construction.  `_scan_hardvs` (experiments/data.py)
    reads the corpus's own `train`, `val` and `test` directories; nothing in the
    harness re-partitions them, and the stratified splitter runs only on the two
    smaller datasets and only between train and validation.  So measure the
    correspondence instead of asserting a mechanism that does not exist.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    splits = payload["splits"]
    labels = sorted({int(record["label"]) for record in splits["train"]})
    if len(labels) != 300:
        raise RuntimeError(f"HARDVS train split covers {len(labels)} classes, expected 300")
    counted: dict[str, np.ndarray] = {}
    for split in ("train", "test"):
        tally: Counter[int] = Counter(int(record["label"]) for record in splits[split])
        if sorted(tally) != labels:
            raise RuntimeError(f"HARDVS {split} split does not cover the train label set")
        counted[split] = np.asarray([tally[label] for label in labels], dtype=float)
    train, test = counted["train"], counted["test"]
    if train.std() == 0.0 or test.std() == 0.0:
        raise RuntimeError("HARDVS split supports are constant across classes")
    # These per-class counts are re-derived here from the manifest, while the split
    # table beside them comes through the aggregates.  Two derivations of one thing
    # that nothing compares are two chances to be wrong, so compare them.
    audited = {
        row["split"]: row
        for row in dataset_splits
        if row["dataset"] == "hardvs"
    }
    for split, counts in (("train", train), ("test", test)):
        audited_row = audited.get(split)
        if audited_row is None:
            raise RuntimeError(f"no audited HARDVS {split} split row to check against")
        observed: dict[str, float] = {
            "samples": float(counts.sum()),
            "classes": float(counts.size),
            "samples_per_class_min": float(counts.min()),
            "samples_per_class_max": float(counts.max()),
        }
        for field, value in observed.items():
            expected = float(audited_row[field])
            if not math.isclose(value, expected):
                raise RuntimeError(
                    f"HARDVS {split} {field} from the split manifest is {value}, "
                    f"but the audited split table reports {expected}"
                )
    correlation = float(np.corrcoef(train, test)[0, 1])
    share = test / train
    spread = float(share.max() / share.min())
    rows = [
        {
            "metric": "train_test_support_pearson_r",
            "value": correlation,
            "unit": "correlation",
        },
        {
            "metric": "train_test_support_share_spread",
            "value": spread,
            "unit": "ratio",
        },
    ]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CSV tables of the five-seed main study that the Supplementary "
                                                 "Material reports, from its aggregates, its T=32 training histories "
                                                 "and the HARDVS split manifest.")
    parser.add_argument("--aggregates", type=Path, default=AGGREGATES,
                        help="folder with the aggregate CSVs and results.manifest.json of the main study "
                             "(default: aggregates/, LPSN_AGGREGATES)")
    parser.add_argument("--runs", type=Path, default=NATIVE,
                        help="folder of the native-length runs, laid out as <dataset>/<model>/T32/seed_<seed>/ "
                             "(default: runs/main/temporal_native, LPSN_RUNS)")
    parser.add_argument("--manifests", type=Path, default=MANIFESTS,
                        help="folder with the HARDVS split manifest hardvs.json "
                             "(default: manifests/)")
    parser.add_argument("--output", type=Path, default=MAIN_STUDY_TABLES,
                        help="output folder for the CSV tables (default: outputs/studies/main_study, LPSN_OUTPUTS)")
    args = parser.parse_args()
    aggregates = args.aggregates.resolve()
    runs = args.runs.resolve()
    output = args.output.resolve()

    inputs = {
        "manifest": aggregates / "results.manifest.json",
        "results": aggregates / "results.csv",
        "training": aggregates / "results_training.csv",
        "paired": aggregates / "results_paired.csv",
        "classwise": aggregates / "results_classwise.csv",
        "confusion": aggregates / "results_confusion_long.csv",
        "benchmark": aggregates / "benchmark_summary.csv",
        "influence": aggregates / "temporal_influence_summary.csv",
        "horizon": aggregates / "temporal_horizon_summary.csv",
        "dataset_splits": aggregates / "dataset_split_characteristics.csv",
        "hardvs_splits": args.manifests.resolve() / "hardvs.json",
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if not runs.is_dir():
        missing.append(str(runs))
    if missing:
        raise FileNotFoundError("missing required inputs: " + ", ".join(missing))

    aggregate_manifest = validate_hashed_json(inputs["manifest"])
    results = read_csv(inputs["results"])
    training = read_csv(inputs["training"])
    paired = read_csv(inputs["paired"])
    classwise = read_csv(inputs["classwise"])
    confusion = read_csv(inputs["confusion"])
    benchmarks = read_csv(inputs["benchmark"])
    influence = read_csv(inputs["influence"])
    horizons = read_csv(inputs["horizon"])
    dataset_splits = read_csv(inputs["dataset_splits"])

    output.mkdir(parents=True, exist_ok=True)
    convergence_rows = build_convergence_aggregate(
        aggregate_manifest, runs, output / "convergence_per_seed.csv"
    )
    hardvs_recall, hardvs_confusions = hardvs_class_summary(classwise, confusion)
    tables = {
        "t32_locked_metrics.csv": t32_table(results, training, confusion),
        "native_temporal_scaling.csv": native_temporal_table(results),
        "matched_density_sparsity.csv": density_table(results),
        "paired_signed_rank_tests.csv": paired_table(paired),
        "convergence_summary.csv": convergence_summary(convergence_rows),
        "hardvs_recall_distribution.csv": hardvs_recall,
        "hardvs_dominant_confusions.csv": hardvs_confusions,
        "fixed_forward_benchmarks.csv": benchmark_table(benchmarks),
        "input_gradient_influence.csv": influence_table(influence),
        "input_gradient_effective_horizon.csv": influence_horizon_table(horizons),
        "hardvs_class_imbalance.csv": hardvs_imbalance_summary(classwise),
        "hardvs_support_payoff.csv": hardvs_support_payoff_summary(classwise),
        "hardvs_split_proportionality.csv": hardvs_split_proportionality(
            dataset_splits, inputs["hardvs_splits"]
        ),
    }
    for name, rows in tables.items():
        write_csv(output / name, rows)
    print(f"convergence_per_seed.csv: {len(convergence_rows)} rows")
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")
    print(f"written to {output}")


if __name__ == "__main__":
    main()
