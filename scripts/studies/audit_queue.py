"""Integrity audit of the control runs (the 40-run protocol and the 10-run kernel-initialization protocol). Read-only;
no test reads.

Checks
  protocol   stored protocol_hash equals the recomputed hash; every config file still matches its frozen sha256;
             the training sources, SpikingJelly files and split manifests match implementation_freeze.json; reused
             baseline checkpoints and per-sample files match their recorded hashes; the two gate runs passed.
  runs       per run: state; for trained runs the config hash, checkpoint hash, epoch count, stopping rule
             (executed = best + patience, or the 200-epoch cap) and finite metrics; for evaluated runs exactly one
             test record and one ledger entry, and a queue start marker (queue_test_started.json) carrying the
             protocol hash and checkpoint hash; for every other run no test marker, ledger, locked metrics, or test
             predictions.
  queue      .train claims belong to runs that are training now; .eval claims exist only for evaluated runs;
             no partial run directory without a live training; failure events are all covered by recorded incidents.
  live       last write of each training log, s/epoch since start, non-finite or error lines in the logs.
Writes evidence/queue_audit.json and prints a summary; exit code 1 if any check fails.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, MANIFESTS, training_source_hashes  # noqa: E402
from experiments.config import file_sha256, stable_hash  # noqa: E402

PATIENCE, CAP = 15, 200
PROTOCOLS = {"main": EVIDENCE / "protocol.json", "kernel_init": EVIDENCE / "protocol_kernel_init.json"}
CLAIMS, LOGS, EVENTS = EVIDENCE / "claims", EVIDENCE / "training_logs", EVIDENCE / "queue_events.jsonl"
TEST_FILES = ("queue_test_started.json", "test_evaluation_ledger.jsonl", "locked_test_metrics.jsonl")


def key_of(run: dict) -> str:
    return f"{run['condition']}__{run['dataset']}__seed_{run['seed']}"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def live_trainings() -> set[str]:
    """Run keys whose training subprocess is alive (experiments.cli train --config <cfg>)."""
    out = subprocess.run(["pgrep", "-af", "experiments.cli train"], capture_output=True, text=True).stdout
    return {line.split("--config", 1)[1].strip() for line in out.splitlines() if "--config" in line}


def main() -> int:
    failures: list[str] = []
    report: dict = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "protocols": {}, "runs": {}, "live": {}}

    def check(ok: bool, message: str) -> None:
        if not ok:
            failures.append(message)

    # protocol integrity
    freeze = json.loads((EVIDENCE / "implementation_freeze.json").read_text())
    training = training_source_hashes()
    src_bad = sorted(p for p in set(training) | set(freeze["training_source_sha256"])
                     if training.get(p) != freeze["training_source_sha256"].get(p))
    check(not src_bad, f"training sources changed since the freeze: {src_bad}")
    import spikingjelly
    sj = Path(spikingjelly.__file__).parent / "activation_based"
    sj_bad = [f for f, h in freeze["spikingjelly_sha256"].items() if file_sha256(sj / f) != h]
    check(not sj_bad, f"SpikingJelly files changed: {sj_bad}")
    man_bad = [d for d, h in freeze["split_manifest_sha256"].items() if file_sha256(MANIFESTS / f"{d}.json") != h]
    check(not man_bad, f"split manifests changed: {man_bad}")
    gate = json.loads((EVIDENCE / "gate_check.json").read_text())
    check(gate.get("gate_passed") is True, "gate_check.json: gate not passed")
    report["implementation"] = {"training_sources_match_freeze": not src_bad,
                                "training_sources_checked": len(freeze["training_source_sha256"]),
                                "spikingjelly_files_checked": len(sj_bad) == 0, "gate_passed": gate.get("gate_passed")}

    protocols = {name: json.loads(path.read_text()) for name, path in PROTOCOLS.items()}
    for name, protocol in protocols.items():
        body = {k: v for k, v in protocol.items() if k != "protocol_hash"}
        recomputed = stable_hash(body)
        check(recomputed == protocol["protocol_hash"], f"{name}: protocol hash mismatch")
        cfg_bad = [key_of(r) for r in protocol["runs"] + protocol["gate_runs"] if file_sha256(Path(r["config"])) != r["sha256"]]
        check(not cfg_bad, f"{name}: configs changed after freezing: {cfg_bad}")
        base_bad = []
        for b in protocol["reused_baselines"]:
            if file_sha256(Path(b["run_dir"]) / "checkpoint_best.pt") != b["checkpoint_sha256"]:
                base_bad.append(f"{b['name']}/{b['dataset']}/{b['seed']} checkpoint")
            if file_sha256(Path(b["per_sample"])) != b["per_sample_sha256"]:
                base_bad.append(f"{b['name']}/{b['dataset']}/{b['seed']} per_sample")
        check(not base_bad, f"{name}: reused baselines changed: {base_bad}")
        report["protocols"][name] = {"protocol_hash": protocol["protocol_hash"], "hash_recomputes": recomputed == protocol["protocol_hash"],
                                     "configs_checked": len(protocol["runs"]) + len(protocol["gate_runs"]), "configs_changed": cfg_bad,
                                     "baselines_checked": len(protocol["reused_baselines"]), "baselines_changed": base_bad}
    if protocols["kernel_init"]["relation_to_main_protocol"]["main_protocol_hash"] != protocols["main"]["protocol_hash"]:
        failures.append("kernel-initialization protocol does not reference the main protocol hash")

    # runs
    live = live_trainings()
    incidents = jsonl(EVIDENCE / "evaluation_incidents.jsonl")
    counts = {}
    for pname, protocol in protocols.items():
        for run in protocol["runs"]:
            key, run_dir = key_of(run), Path(run["run_dir"])
            training_now = run["config"] in live
            present = {f: (run_dir / f).exists() for f in TEST_FILES}
            # files only a test evaluation writes (training writes validation_confusion_best.npy and no others)
            test_predictions = sorted(p.name for pattern in ("per_sample_*", "confusion_*", "evaluation_manifests", "*test*")
                                      for p in run_dir.glob(pattern)
                                      if p.name not in TEST_FILES and not p.name.startswith("queue_test_started.aborted_")) \
                if run_dir.exists() else []
            row: dict = {"protocol": pname, "training_now": training_now}
            result_path = run_dir / "train_result.json"
            if result_path.exists():
                done = json.loads(result_path.read_text())
                metrics = jsonl(run_dir / "metrics.jsonl")
                executed, best = done["executed_epochs"], done["best_epoch"]
                check(done["config_hash"] == run["config_hash"], f"{key}: config hash differs")
                check(file_sha256(run_dir / "checkpoint_best.pt") == done["checkpoint_sha256"], f"{key}: checkpoint changed")
                check(len(metrics) == executed, f"{key}: {len(metrics)} metric rows vs {executed} executed epochs")
                check(executed == best + PATIENCE or executed == CAP, f"{key}: stopping rule (best {best}, executed {executed})")
                check(all(finite(m) for m in metrics), f"{key}: non-finite metrics")
                check(not training_now, f"{key}: trained but a training process is still alive")
                row.update(best_epoch=best, executed_epochs=executed, best_validation_macro_f1=done["best_validation_value"])
                if present["locked_test_metrics.jsonl"]:
                    locked = jsonl(run_dir / "locked_test_metrics.jsonl")
                    ledger = jsonl(run_dir / "test_evaluation_ledger.jsonl")
                    marker = json.loads((run_dir / "queue_test_started.json").read_text()) if present["queue_test_started.json"] else {}
                    check(len(locked) == 1, f"{key}: {len(locked)} locked test records")
                    check(len(ledger) == 1, f"{key}: {len(ledger)} test ledger entries")
                    check(marker.get("protocol_hash") == protocol["protocol_hash"], f"{key}: start marker protocol hash")
                    check(marker.get("checkpoint_sha256") == done["checkpoint_sha256"], f"{key}: start marker checkpoint hash")
                    check((CLAIMS / f"{key}.eval").exists(), f"{key}: evaluated without an .eval claim")
                    aborted = sorted(p.name for p in run_dir.glob("queue_test_started.aborted_*"))
                    if aborted:
                        check(any(i.get("run") == key for i in incidents), f"{key}: aborted marker without a recorded incident")
                    row.update(state="evaluated", test_macro_f1=locked[0]["macro_f1"], test_accuracy=locked[0]["accuracy"],
                               aborted_markers=aborted)
                else:
                    row["state"] = "trained"
            else:
                row["state"] = "training" if training_now else ("partial" if run_dir.exists() and any(run_dir.iterdir()) else "pending")
                check(row["state"] != "partial", f"{key}: partial run directory without a live training")
                check(training_now == (CLAIMS / f"{key}.train").exists(), f"{key}: .train claim does not match a live training")
            if row["state"] != "evaluated":
                check(not any(present.values()), f"{key}: test files present before evaluation: {present}")
                check(not test_predictions, f"{key}: test prediction files present: {test_predictions}")
                check(not (CLAIMS / f"{key}.eval").exists(), f"{key}: stray .eval claim would block evaluation")
            counts.setdefault(pname, {}).setdefault(f"{run['dataset']}:{row['state']}", 0)
            counts[pname][f"{run['dataset']}:{row['state']}"] += 1
            report["runs"][key] = row
    known = {key_of(r) + s for p in protocols.values() for r in p["runs"] + p["gate_runs"] for s in (".train", ".eval")}
    stray = sorted(p.name for p in CLAIMS.iterdir() if p.name not in known)
    check(not stray, f"claims for unknown runs: {stray}")
    events = jsonl(EVENTS)
    failed = [e for e in events if e["kind"] in ("train_failed", "evaluate_failed")]
    unexplained = [e for e in failed if not any(i.get("run") == e.get("run") for i in incidents)]
    check(not unexplained, f"failure events without a recorded incident: {unexplained}")
    report["counts"], report["failure_events"], report["incidents"] = counts, failed, len(incidents)

    # live trainings
    for key, row in report["runs"].items():
        if row["state"] != "training":
            continue
        log = LOGS / f"{key}.log"
        text = log.read_text(errors="ignore")
        epochs = [json.loads(x) for x in text.splitlines() if x.startswith('{"epoch"')]
        start = next(e for e in reversed(events) if e.get("kind") == "train_start" and e.get("run") == key)["at"]
        started = time.mktime(time.strptime(start, "%Y-%m-%dT%H:%M:%S%z"))
        age = time.time() - log.stat().st_mtime
        bad = [x[:160] for x in text.splitlines() if any(t in x for t in ("Traceback", "Error", "nan,", "NaN", "inf,"))]
        check(age < 900, f"{key}: log not written for {age:.0f} s")
        check(not bad, f"{key}: suspicious log lines: {bad[:3]}")
        last = epochs[-1] if epochs else {}
        report["live"][key] = {"started": start, "epoch": last.get("epoch", 0), "best_epoch": last.get("best_epoch"),
                               "validation_macro_f1": last.get("validation_macro_f1"),
                               "s_per_epoch": (log.stat().st_mtime - started) / max(last.get("epoch", 1), 1),
                               "last_write_s": round(age)}

    report["failures"] = failures
    report["passed"] = not failures
    (EVIDENCE / "queue_audit.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps({k: report[k] for k in ("checked_at", "passed", "failures", "counts", "implementation", "protocols", "live")},
                     indent=1, default=str))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
