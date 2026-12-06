"""Summarize the control-run queue: per-run state, latest epoch, best epoch, s/epoch, ETA bounds."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE  # noqa: E402

# LPSN_PROTOCOL selects another protocol (e.g. evidence/protocol_kernel_init.json), as in run_queue.py
PROTOCOL = json.loads(Path(os.environ.get("LPSN_PROTOCOL", str(EVIDENCE / "protocol.json"))).read_text())
STARTS = {e["run"]: e["at"] for e in map(json.loads, (EVIDENCE / "queue_events.jsonl").read_text().splitlines())
          if e.get("kind") == "train_start"}


def latest(log: Path) -> dict | None:
    if not log.exists():
        return None
    last = None
    for line in log.read_text(errors="ignore").splitlines():
        if line.startswith('{"epoch"'):
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                pass
    return last


def main() -> None:
    counts = {"trained": 0, "evaluated": 0, "running": 0, "pending": 0}
    rows = []
    for run in PROTOCOL["runs"] + PROTOCOL["gate_runs"]:
        key = f"{run['condition']}__{run['dataset']}__seed_{run['seed']}"
        run_dir = Path(run["run_dir"])
        log = EVIDENCE / "training_logs" / f"{key}.log"
        if (run_dir / "locked_test_metrics.jsonl").exists():
            state = "evaluated"
        elif (run_dir / "train_result.json").exists():
            state = "trained"
        elif log.exists():
            state = "running"
        else:
            state = "pending"
        if run in PROTOCOL["runs"]:
            counts[state] += 1
            if state == "evaluated":
                counts["trained"] += 1
        info = latest(log)
        extra = ""
        if info and state == "running":
            age = time.time() - log.stat().st_mtime
            # start from the queue's train_start event (st_ctime changes on every write), end at the last epoch line
            elapsed = log.stat().st_mtime - time.mktime(time.strptime(STARTS[key], "%Y-%m-%dT%H:%M:%S%z"))
            per_epoch = elapsed / max(info["epoch"], 1)
            stale = info["epoch"] - info["best_epoch"]
            extra = (f" epoch={info['epoch']} best={info['best_epoch']} stale={stale} val_f1={info['validation_macro_f1']:.4f}"
                     f" s/epoch~{per_epoch:.0f} remaining<= {(200 - info['epoch']) * per_epoch / 3600:.1f}h"
                     f" (>= {(15 - stale) * per_epoch / 3600:.2f}h) last_write={age:.0f}s ago")
        elif state in ("trained", "evaluated"):
            done = json.loads((run_dir / "train_result.json").read_text())
            extra = f" best_epoch={done['best_epoch']} executed={done['executed_epochs']} val_f1={done['best_validation_value']:.4f}"
        rows.append(f"{state:9s} {key}{extra}")
    print("\n".join(r for r in rows if not r.startswith("pending")))
    print(json.dumps(counts), "of", len(PROTOCOL["runs"]), "| PAUSE" if (EVIDENCE / "PAUSE").exists() else "")


if __name__ == "__main__":
    main()
