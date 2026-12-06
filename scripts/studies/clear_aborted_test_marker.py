"""Clear the queue's test-evaluation marker of a run whose locked-test evaluation aborted before any test example was read.

Checks, for the named run of the given protocol: no locked_test_metrics.jsonl, no test_evaluation_ledger.jsonl, no
test prediction file; the evaluation log ends in a CUDA out-of-memory error raised while the model was being built
or moved to the GPU (inside experiments.cli._load_checkpoint, before the test dataset is constructed). If all hold,
renames the marker queue_test_started.json to queue_test_started.aborted_<time>.json and a test_read_reservations
folder, if present, to test_read_reservations.aborted_<time>, removes the evaluation claim, and appends the incident
to evidence/evaluation_incidents.jsonl. Refuses otherwise.

Usage: clear_aborted_test_marker.py PROTOCOL_JSON RUN_KEY   (RUN_KEY = condition__dataset__seed_N)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE  # noqa: E402


def main() -> None:
    protocol = json.loads(Path(sys.argv[1]).read_text())
    key = sys.argv[2]
    run = next(r for r in protocol["runs"] if f"{r['condition']}__{r['dataset']}__seed_{r['seed']}" == key)
    run_dir = Path(run["run_dir"])
    marker = run_dir / "queue_test_started.json"
    reservations = run_dir / "test_read_reservations"
    log = EVIDENCE / "training_logs" / f"{key}.evaluate.log"
    text = log.read_text()
    tail = text[text.rfind("Traceback"):]
    checks = {
        "marker_present": marker.exists(),
        "no_locked_test_metrics": not (run_dir / "locked_test_metrics.jsonl").exists(),
        "no_test_ledger": not (run_dir / "test_evaluation_ledger.jsonl").exists(),
        "no_test_prediction_files": not any(p.name.startswith(("test_", "per_sample")) and p not in (marker, reservations)
                                            for p in run_dir.iterdir()),
        "log_is_single_traceback": text.lstrip().startswith("Traceback") and text.count("Traceback") == 1,
        "error_is_cuda_oom": "CUDA error: out of memory" in tail,
        "raised_in_model_load": "in _load_checkpoint" in tail and "model = _model(config)" in tail,
        "test_dataset_not_built": "build_dataset" not in tail and "evaluate_model" not in tail,
    }
    if not all(checks.values()):
        raise SystemExit(f"refusing: {json.dumps(checks)}")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    archived = run_dir / f"queue_test_started.aborted_{stamp}.json"
    archived_reservations = run_dir / f"test_read_reservations.aborted_{stamp}" if reservations.exists() else None
    record = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "protocol_hash": protocol["protocol_hash"], "run": key,
              "marker": json.loads(marker.read_text()), "archived_marker": str(archived),
              "archived_test_read_reservations": str(archived_reservations) if archived_reservations else None,
              "evaluation_log": str(log), "archived_log": str(log.with_suffix(f".aborted_{stamp}.log")),
              "cause": "CUDA out of memory while building the model before checkpoint loading", "checks": checks,
              "action": "marker archived, evaluation claim removed; the evaluation can be repeated"}
    marker.rename(archived)
    if archived_reservations is not None:
        reservations.rename(archived_reservations)
    log.rename(log.with_suffix(f".aborted_{stamp}.log"))
    (EVIDENCE / "claims" / f"{key}.eval").unlink(missing_ok=True)
    with (EVIDENCE / "evaluation_incidents.jsonl").open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
