"""Integrity audit of the studies run from evidence/protocol_<study>.json. Read-only.

Usage: audit_studies.py [--study replication matched_controls dvs_lip_hardvs30]

Mirrors audit_queue.py (which covers the control and kernel-initialization protocols), per study:
  protocol  the stored protocol_hash recomputes; run and gate configs match their frozen sha256; the training sources
            match the hashes recorded in the protocol and in implementation_freeze_<study>.json; the SpikingJelly files
            and the split manifests match that freeze; reused runs' checkpoints and per-sample files match their
            recorded hashes; the gate check passed, for this protocol, before the first study run.
  runs      trained runs: config hash, checkpoint hash, one metric row per epoch, stopping rule (executed = best +
            patience, or the run's epoch cap), finite metrics. Evaluated runs: one locked test record, one ledger
            entry, a queue start marker (queue_test_started.json) with the protocol and checkpoint hashes, an .eval
            claim. Every other run: no test files, no test predictions, no .eval claim.
  order     a dataset block is test-evaluated only after its last training finished (event log and start markers).
  queue     .train claims belong to live trainings; no partial run directory without a live training; no failure events.
  scripts   scripts under scripts/ that differ from the freeze record; scripts/studies/run_queue.py and
            scripts/common/paths.py must not differ.
  live      for a running training: log age, epoch, best epoch, s/epoch, error or non-finite lines.
Writes evidence/queue_audit_studies.json and prints a summary; exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, MANIFESTS, REPOSITORY, training_source_hashes  # noqa: E402
from experiments.config import file_sha256, stable_hash  # noqa: E402

STUDIES = ("replication", "matched_controls", "dvs_lip_hardvs30")
PATIENCE = 15
RUNTIME_SCRIPTS = ("scripts/studies/run_queue.py", "scripts/common/paths.py")
CLAIMS, LOGS = EVIDENCE / "claims", EVIDENCE / "training_logs"
TEST_FILES = ("queue_test_started.json", "test_evaluation_ledger.jsonl", "locked_test_metrics.jsonl")


def key_of(run: dict) -> str:
    return f"{run['condition']}__{run['dataset']}__seed_{run['seed']}"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def when(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S%z")


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def live_trainings() -> set[str]:
    """Config paths of live training subprocesses (experiments.cli train --config <cfg>)."""
    out = subprocess.run(["pgrep", "-af", "experiments.cli train"], capture_output=True, text=True).stdout
    return {line.split("--config", 1)[1].strip() for line in out.splitlines() if "--config" in line}


def epoch_cap(config: Path) -> int:
    return next(int(line.split(":")[1]) for line in config.read_text().splitlines() if line.startswith("epochs:"))


def audit(study: str, live: set[str], failures: list[str]) -> dict:
    def check(ok: bool, message: str) -> None:
        if not ok:
            failures.append(f"{study}: {message}")

    protocol = json.loads((EVIDENCE / f"protocol_{study}.json").read_text())
    freeze = json.loads((EVIDENCE / protocol["implementation_freeze"]).read_text())
    events = jsonl(EVIDENCE / protocol["events"])
    report: dict = {"protocol_hash": protocol["protocol_hash"]}

    # protocol and implementation
    body = {k: v for k, v in protocol.items() if k != "protocol_hash"}
    report["hash_recomputes"] = stable_hash(body) == protocol["protocol_hash"]
    check(report["hash_recomputes"], "protocol hash does not recompute")
    training = training_source_hashes()
    recorded = (protocol["training_source_sha256"], freeze["training_source_sha256"])
    sources_changed = sorted({p for hashes in recorded for p in set(hashes) | set(training) if hashes.get(p) != training.get(p)})
    check(not sources_changed, f"training sources differ from the protocol and freeze: {sources_changed}")
    import spikingjelly
    sj = Path(spikingjelly.__file__).parent / "activation_based"
    sj_changed = [f for f, h in freeze["spikingjelly_sha256"].items() if file_sha256(sj / f) != h]
    check(not sj_changed, f"SpikingJelly files changed: {sj_changed}")
    manifests = protocol.get("split_manifests") or {}
    manifests_changed = [d for d, h in freeze["split_manifest_sha256"].items()
                         if file_sha256(Path(manifests.get(d, MANIFESTS / f"{d}.json"))) != h]
    check(not manifests_changed, f"split manifests changed: {manifests_changed}")
    scripts_changed = sorted(n for n, h in freeze["scripts_sha256"].items()
                             if not (REPOSITORY / n).exists() or file_sha256(REPOSITORY / n) != h)
    check(not set(scripts_changed) & set(RUNTIME_SCRIPTS), f"queue scripts changed since the freeze: {scripts_changed}")
    configs_changed = [key_of(r) for r in protocol["runs"] + protocol["gate_runs"] if file_sha256(Path(r["config"])) != r["sha256"]]
    check(not configs_changed, f"configs changed after freezing: {configs_changed}")
    reused = protocol.get("reused_runs") or protocol.get("five_seed_runs") or []
    reused_changed = []
    for b in reused:
        if file_sha256(Path(b["run_dir"]) / "checkpoint_best.pt") != b["checkpoint_sha256"]:
            reused_changed.append(f"{b['name']}/{b['dataset']}/{b['seed']} checkpoint")
        if file_sha256(Path(b["per_sample"])) != b["per_sample_sha256"]:
            reused_changed.append(f"{b['name']}/{b['dataset']}/{b['seed']} per_sample")
    check(not reused_changed, f"reused runs changed: {reused_changed}")
    report.update(sources_checked=len(freeze["training_source_sha256"]), sources_changed=sources_changed,
                  spikingjelly_changed=sj_changed, manifests_changed=manifests_changed,
                  configs_checked=len(protocol["runs"]) + len(protocol["gate_runs"]), configs_changed=configs_changed,
                  reused_checked=len(reused), reused_changed=reused_changed, scripts_changed_since_freeze=scripts_changed)

    # gate before the first study run
    study_keys = {key_of(r) for r in protocol["runs"]}
    first_study_start = next((when(e["at"]) for e in events if e["kind"] == "train_start" and e["run"] in study_keys), None)
    gate_path = EVIDENCE / protocol["gate_check"]
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    report["gate"] = {"passed": gate.get("gate_passed"), "checked_at": gate.get("checked_at")}
    if first_study_start is not None:
        check(gate.get("gate_passed") is True and gate.get("protocol_hash") == protocol["protocol_hash"]
              and gate.get("training_source_sha256") == protocol["training_source_sha256"],
              "study runs started without a passed gate for this protocol")
        check(gate.get("checked_at") is not None and when(gate["checked_at"]) <= first_study_start, "gate checked after the first study run")

    # runs
    counts: dict = {}
    states: dict = {}
    for run in protocol["runs"]:
        key, run_dir = key_of(run), Path(run["run_dir"])
        training_now = run["config"] in live
        present = {f: (run_dir / f).exists() for f in TEST_FILES}
        test_predictions = sorted(p.name for pattern in ("per_sample_*", "confusion_*", "evaluation_manifests", "*test*")
                                  for p in run_dir.glob(pattern) if p.name not in TEST_FILES) if run_dir.exists() else []
        row: dict = {}
        result_path = run_dir / "train_result.json"
        if result_path.exists():
            done = json.loads(result_path.read_text())
            metrics = jsonl(run_dir / "metrics.jsonl")
            executed, best, cap = done["executed_epochs"], done["best_epoch"], epoch_cap(Path(run["config"]))
            check(done["config_hash"] == run["config_hash"], f"{key}: config hash differs")
            check(file_sha256(run_dir / "checkpoint_best.pt") == done["checkpoint_sha256"], f"{key}: checkpoint changed")
            check(len(metrics) == executed, f"{key}: {len(metrics)} metric rows vs {executed} executed epochs")
            check(executed == best + PATIENCE or executed == cap, f"{key}: stopping rule (best {best}, executed {executed}, cap {cap})")
            check(all(finite(m) for m in metrics), f"{key}: non-finite metrics")
            check(not training_now, f"{key}: trained but a training process is still alive")
            row.update(best_epoch=best, executed_epochs=executed, cap_hit=executed == cap)
            if present["locked_test_metrics.jsonl"]:
                locked = jsonl(run_dir / "locked_test_metrics.jsonl")
                ledger = jsonl(run_dir / "test_evaluation_ledger.jsonl")
                marker = json.loads((run_dir / "queue_test_started.json").read_text()) if present["queue_test_started.json"] else {}
                check(len(locked) == 1, f"{key}: {len(locked)} locked test records")
                check(len(ledger) == 1, f"{key}: {len(ledger)} test ledger entries")
                check(marker.get("protocol_hash") == protocol["protocol_hash"], f"{key}: start marker protocol hash")
                check(marker.get("checkpoint_sha256") == done["checkpoint_sha256"], f"{key}: start marker checkpoint hash")
                check((CLAIMS / f"{key}.eval").exists(), f"{key}: evaluated without an .eval claim")
                check(not list(run_dir.glob("queue_test_started.aborted_*")), f"{key}: aborted test marker")
                row.update(state="evaluated", test_started_at=marker.get("started_at"))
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
        counts.setdefault(run["dataset"], {}).setdefault(row["state"], 0)
        counts[run["dataset"]][row["state"]] += 1
        states[key] = row
    report["counts"] = counts
    report["cap_hits"] = sorted(k for k, r in states.items() if r.get("cap_hit"))

    # order: no test read of a block before its last training finished
    order = {}
    for dataset in protocol["datasets"]:
        block = [key_of(r) for r in protocol["runs"] if r["dataset"] == dataset]
        starts = [when(e["at"]) for e in events if e["kind"] == "evaluated" and e["run"] in block]
        starts += [when(states[k]["test_started_at"]) for k in block if states[k].get("test_started_at")]
        if not starts:
            order[dataset] = "not evaluated"
            continue
        done_at = {e["run"]: when(e["at"]) for e in events if e["kind"] == "train_done" and e["run"] in block}
        ok = len(done_at) == len(block) and max(done_at.values()) <= min(starts)
        check(ok, f"{dataset}: test evaluation started before the block finished training")
        order[dataset] = {"last_training_done": max(done_at.values()).isoformat() if done_at else None,
                          "first_test_start": min(starts).isoformat(), "ok": ok}
    report["order"] = order

    # queue
    failed = [e for e in events if "fail" in e["kind"] or "abort" in e["kind"]]
    check(not failed, f"failure events: {failed}")
    report["failure_events"] = failed

    # live training
    report["live"] = {}
    for key, row in states.items():
        if row["state"] != "training":
            continue
        log = LOGS / f"{key}.log"
        text = log.read_text(errors="ignore")
        epochs = [json.loads(x) for x in text.splitlines() if x.startswith('{"epoch"')]
        start = next(e for e in reversed(events) if e["kind"] == "train_start" and e["run"] == key)["at"]
        age = time.time() - log.stat().st_mtime
        bad = [x[:160] for x in text.splitlines() if any(t in x for t in ("Traceback", "Error", "nan,", "NaN", "inf,"))]
        check(age < 900, f"{key}: log not written for {age:.0f} s")
        check(not bad, f"{key}: suspicious log lines: {bad[:3]}")
        last = epochs[-1] if epochs else {}
        report["live"][key] = {"started": start, "epoch": last.get("epoch", 0), "best_epoch": last.get("best_epoch"),
                               "validation_macro_f1": last.get("validation_macro_f1"),
                               "s_per_epoch": round((log.stat().st_mtime - when(start).timestamp()) / max(last.get("epoch", 1), 1), 1),
                               "last_write_s": round(age)}
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", nargs="+", default=list(STUDIES), choices=STUDIES)
    args = parser.parse_args()
    failures: list[str] = []
    live = live_trainings()
    report = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "studies": {s: audit(s, live, failures) for s in args.study}}
    known = {key_of(r) + s for name in STUDIES for r in json.loads((EVIDENCE / f"protocol_{name}.json").read_text())["runs"]
             for s in (".train", ".eval")}
    report["live_trainings"] = sorted(live)
    report["train_claims_outside_studies"] = sorted(p.name for p in CLAIMS.glob("*.train") if p.name not in known)
    if report["train_claims_outside_studies"]:
        failures.append(f"train claims for runs outside these studies: {report['train_claims_outside_studies']}")
    report["failures"] = failures
    report["passed"] = not failures
    (EVIDENCE / "queue_audit_studies.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    summary = {s: {k: r[k] for k in ("hash_recomputes", "configs_changed", "sources_changed",
                                     "reused_changed", "scripts_changed_since_freeze", "gate", "counts", "cap_hits", "order", "live")}
               for s, r in report["studies"].items()}
    print(json.dumps({"checked_at": report["checked_at"], "passed": report["passed"], "failures": failures, **summary},
                     indent=1, default=str))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
