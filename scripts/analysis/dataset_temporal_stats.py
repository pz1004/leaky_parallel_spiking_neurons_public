"""Dataset temporal characteristics from per-sample test records (CPU). Writes evidence/dataset_temporal_stats.json.

Timestamp units verified from raw files: CIFAR10-DVS and HARDVS in microseconds, DVS-Gesture (.npy) in milliseconds.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, HARDVS_MAIN, NATIVE  # noqa: E402
from scripts.common.stats_lib import clean_record, per_sample  # noqa: E402

UNIT_TO_MS = {"cifar10_dvs": 1e-3, "dvs_gesture": 1.0, "hardvs": 1e-3}
CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11, "hardvs": 300}


def main() -> None:
    out = {}
    cases = [("cifar10_dvs", 16, NATIVE / "cifar10_dvs" / "psn" / "T16" / "seed_42"),
             ("cifar10_dvs", 32, NATIVE / "cifar10_dvs" / "psn" / "T32" / "seed_42"),
             ("dvs_gesture", 16, NATIVE / "dvs_gesture" / "psn" / "T16" / "seed_42"),
             ("dvs_gesture", 32, NATIVE / "dvs_gesture" / "psn" / "T32" / "seed_42"),
             ("hardvs", 16, HARDVS_MAIN / "hardvs" / "psn" / "T16" / "seed_42")]
    for ds, T, run_dir in cases:
        rows = per_sample(run_dir, clean_record(run_dir))
        dur_ms = [r["duration"] * UNIT_TO_MS[ds] for r in rows]
        events = [r["event_count"] for r in rows]
        active = [r["active_bin_fraction"] for r in rows]
        out[f"{ds}/T{T}"] = {
            "split": "test", "samples": len(rows), "classes": CLASSES[ds],
            "mean_duration_ms": st.mean(dur_ms), "median_duration_ms": st.median(dur_ms),
            "mean_bin_duration_ms": st.mean(dur_ms) / T,
            "mean_events_per_recording": st.mean(events), "mean_events_per_bin": st.mean(events) / T,
            "mean_active_bin_fraction": st.mean(active),
            "a1_kernel_half_life_ms": st.mean(dur_ms) / T,   # lambda=1/2 per bin: half-life of one bin
        }
    (EVIDENCE / "dataset_temporal_stats.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
