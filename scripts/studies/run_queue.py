"""Resumable, pausable queue for the runs of a frozen study protocol (and its gate runs).

Usage (LPSN_PROTOCOL selects the protocol; default evidence/protocol.json, the 40-run control study):
  run_queue.py --gates                      # run the gate runs, then compare (writes the protocol's gate check file)
  run_queue.py --worker 1 [--pause-after-block dvs_gesture] [--recover]
  run_queue.py --evaluate                   # locked-test evaluation of every dataset whose trainings are all complete

A protocol may name its dataset order (datasets), implementation freeze, gate check and event files; protocols without
these keys use those of the 40-run control study. Every training and evaluation runs this repository's training code,
whose source hashes must equal those recorded in the protocol's implementation freeze (and in the protocol, if it
records them).

Pause: create evidence/PAUSE; each worker finishes its current run and exits ("paused_idle").
Training holds a shared flock on evidence/gpu.lock; the measurement window takes it exclusively.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import DATASETS, EVIDENCE, NATIVE, PY, REPOSITORY, training_source_hashes  # noqa: E402

# LPSN_PROTOCOL selects another frozen protocol (e.g. evidence/protocol_kernel_init.json); default: the 40-run protocol.
# main() reads it with load_protocol(), which sets the protocol-dependent names below.
PROTOCOL_PATH = Path(os.environ.get("LPSN_PROTOCOL", str(EVIDENCE / "protocol.json")))
PROTOCOL: dict = {}
FREEZE: dict = {}
QUEUE_DATASETS = DATASETS
GATE_CHECK = EVIDENCE / "gate_check.json"
LOGS = EVIDENCE / "training_logs"
CLAIMS = EVIDENCE / "claims"
STATUS = EVIDENCE / "status"
EVENTS = EVIDENCE / "queue_events.jsonl"
PAUSE = EVIDENCE / "PAUSE"
GPU_LOCK = EVIDENCE / "gpu.lock"
MIN_FREE_GB = 10.0


def load_protocol() -> None:
    """Read the protocol selected by LPSN_PROTOCOL and its implementation freeze."""
    global PROTOCOL, FREEZE, QUEUE_DATASETS, GATE_CHECK, EVENTS
    PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
    FREEZE = json.loads((EVIDENCE / PROTOCOL.get("implementation_freeze", "implementation_freeze.json")).read_text())
    QUEUE_DATASETS = PROTOCOL.get("datasets", DATASETS)
    GATE_CHECK = EVIDENCE / PROTOCOL.get("gate_check", "gate_check.json")
    EVENTS = EVIDENCE / PROTOCOL.get("events", "queue_events.jsonl")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def event(**fields) -> None:
    fields["at"] = now()
    with EVENTS.open("a") as handle:
        handle.write(json.dumps(fields, sort_keys=True) + "\n")
    print(json.dumps(fields, sort_keys=True), flush=True)


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def key_of(run: dict) -> str:
    return f"{run['condition']}__{run['dataset']}__seed_{run['seed']}"


def env() -> dict:
    out = dict(os.environ)
    out.update({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "LPSN_READONLY_FRAME_CACHE": "1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": FREEZE["a100_uuid"],
                "PYTHONUNBUFFERED": "1"})
    return out


def preflight(run: dict) -> None:
    current = training_source_hashes()
    recorded = (FREEZE["training_source_sha256"], PROTOCOL.get("training_source_sha256", FREEZE["training_source_sha256"]))
    changed = sorted({name for hashes in recorded for name in set(hashes) | set(current) if hashes.get(name) != current.get(name)})
    if changed:
        raise RuntimeError(f"training code changed since the implementation freeze: {changed}")
    if sha256(Path(run["config"])) != run["sha256"]:
        raise RuntimeError(f"config changed after freezing: {run['config']}")
    free = shutil.disk_usage(EVIDENCE).free / 1e9
    if free < MIN_FREE_GB:
        raise RuntimeError(f"only {free:.1f} GB free")


def write_status(worker: str, **fields) -> None:
    STATUS.mkdir(parents=True, exist_ok=True)
    (STATUS / f"worker_{worker}.json").write_text(json.dumps({"updated": now(), **fields}, indent=2))


def train(run: dict, worker: str, recover: bool) -> str:
    run_dir = Path(run["run_dir"])
    if (run_dir / "train_result.json").exists():
        return "done"
    if run_dir.exists() and any(run_dir.iterdir()):
        if not recover:
            raise RuntimeError(f"partial run present (use --recover): {run_dir}")
        archive = run_dir.with_name(run_dir.name + f".partial_{int(time.time())}")
        run_dir.rename(archive)
        event(kind="recovered_partial", run=key_of(run), archive=str(archive))
    preflight(run)
    log = LOGS / f"{key_of(run)}.log"
    write_status(worker, state="training", run=key_of(run), log=str(log), started=now())
    event(kind="train_start", run=key_of(run), worker=worker)
    started = time.time()
    with GPU_LOCK.open("a") as lock, log.open("w") as out:
        fcntl.flock(lock, fcntl.LOCK_SH)
        proc = subprocess.run([str(PY), "-m", "experiments.cli", "train", "--config", run["config"]],
                              cwd=REPOSITORY, env=env(), stdout=out, stderr=subprocess.STDOUT)
        fcntl.flock(lock, fcntl.LOCK_UN)
    result = run_dir / "train_result.json"
    if proc.returncode != 0 or not result.exists():
        event(kind="train_failed", run=key_of(run), returncode=proc.returncode, log=str(log))
        raise RuntimeError(f"training failed for {key_of(run)}; see {log}")
    done = json.loads(result.read_text())
    if done["config_hash"] != run["config_hash"]:
        raise RuntimeError(f"config hash mismatch after training {key_of(run)}")
    event(kind="train_done", run=key_of(run), worker=worker, hours=round((time.time() - started) / 3600, 3),
          best_epoch=done["best_epoch"], executed_epochs=done["executed_epochs"],
          best_validation_macro_f1=done["best_validation_value"])
    return "trained"


def claim(name: str, worker: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(CLAIMS / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        handle.write(json.dumps({"worker": worker, "at": now()}))
    return True


def release(name: str) -> None:
    (CLAIMS / name).unlink(missing_ok=True)


def run_worker(worker: str, recover: bool, pause_after_block: str | None) -> None:
    for dataset in QUEUE_DATASETS:
        block = [r for r in PROTOCOL["runs"] if r["dataset"] == dataset]
        for run in block:
            if PAUSE.exists():
                write_status(worker, state="paused_idle")
                event(kind="paused_idle", worker=worker)
                return
            if (Path(run["run_dir"]) / "train_result.json").exists():
                continue
            name = key_of(run) + ".train"
            if not claim(name, worker):
                continue
            try:
                train(run, worker, recover)
            finally:
                release(name)
        # wait until every run of the block is trained (another worker may still be busy)
        while not all((Path(r["run_dir"]) / "train_result.json").exists() for r in block):
            if PAUSE.exists():
                write_status(worker, state="paused_idle")
                event(kind="paused_idle", worker=worker)
                return
            write_status(worker, state="waiting_for_block", block=dataset)
            time.sleep(60)
        if pause_after_block == dataset and not PAUSE.exists():
            PAUSE.write_text(json.dumps({"reason": f"pause after block {dataset}", "at": now()}))
            event(kind="pause_after_block", block=dataset, worker=worker)
            write_status(worker, state="paused_idle")
            return
    write_status(worker, state="all_trained")
    event(kind="worker_finished", worker=worker)


def evaluate_dataset(dataset: str) -> None:
    block = [r for r in PROTOCOL["runs"] if r["dataset"] == dataset]
    if not all((Path(r["run_dir"]) / "train_result.json").exists() for r in block):
        print(f"{dataset}: trainings incomplete; no test reads")
        return
    for run in block:
        run_dir = Path(run["run_dir"])
        if (run_dir / "locked_test_metrics.jsonl").exists():
            continue
        name = key_of(run) + ".eval"
        if not claim(name, "eval"):
            continue
        done = json.loads((run_dir / "train_result.json").read_text())
        if done["config_hash"] != run["config_hash"]:
            raise RuntimeError(f"config hash mismatch {key_of(run)}")
        if sha256(run_dir / "checkpoint_best.pt") != done["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint changed after training {key_of(run)}")
        for marker in ("queue_test_started.json", "test_evaluation_ledger.jsonl", "locked_test_metrics.jsonl"):
            if (run_dir / marker).exists():
                raise RuntimeError(f"test read already started/recorded for {key_of(run)}: {marker}")
        reservations = run_dir / "test_read_reservations"
        if reservations.exists() and any(reservations.iterdir()):
            raise RuntimeError(f"test read already reserved for {key_of(run)}: {reservations.name}")
        with (run_dir / "queue_test_started.json").open("x") as handle:
            json.dump({"started_at": now(), "checkpoint_sha256": done["checkpoint_sha256"],
                       "protocol_hash": PROTOCOL["protocol_hash"]}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        log = LOGS / f"{key_of(run)}.evaluate.log"
        with GPU_LOCK.open("a") as lock, log.open("w") as out:
            fcntl.flock(lock, fcntl.LOCK_SH)
            proc = subprocess.run([str(PY), "-m", "experiments.cli", "evaluate", "--config", run["config"]],
                                  cwd=REPOSITORY, env=env(), stdout=out, stderr=subprocess.STDOUT)
            fcntl.flock(lock, fcntl.LOCK_UN)
        if proc.returncode != 0:
            event(kind="evaluate_failed", run=key_of(run), log=str(log))
            raise RuntimeError(f"evaluation failed {key_of(run)}")
        rec = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()][0]
        event(kind="evaluated", run=key_of(run), test_accuracy=rec["accuracy"], test_macro_f1=rec["macro_f1"])


DETERMINISTIC = ("accuracy", "loss", "macro_f1", "macro_precision", "macro_recall", "balanced_accuracy",
                 "firing_rate", "layer_firing_rates", "samples")


def strip(record: dict) -> dict:
    out = {"epoch": record["epoch"], "improved": record.get("improved")}
    for part in ("train", "validation"):
        out[part] = {k: v for k, v in record.get(part, {}).items() if k in DETERMINISTIC}
    return out


def compare_replay(run_dir: Path, reference: Path) -> dict:
    """Bit-identity of a replayed run and its reference: per-epoch deterministic metrics and selected weights."""
    import torch
    a = [strip(json.loads(x)) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()]
    b = [strip(json.loads(x)) for x in (reference / "metrics.jsonl").read_text().splitlines() if x.strip()]
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    ca = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    cb = torch.load(reference / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    same_weights = (ca["epoch"] == cb["epoch"] and ca["model_state_dict"].keys() == cb["model_state_dict"].keys()
                    and all(torch.equal(ca["model_state_dict"][k], cb["model_state_dict"][k]) for k in ca["model_state_dict"]))
    identical = len(a) == len(b) and first_diff is None and bool(same_weights)
    return {"replay_epochs": len(a), "reference_epochs": len(b), "metrics_identical": len(a) == len(b) and first_diff is None,
            "first_differing_epoch_index": first_diff, "selected_weights_identical": bool(same_weights),
            "replay_selected_epoch": ca["epoch"], "reference_selected_epoch": cb["epoch"], "identical": identical}


def run_protocol_gates(recover: bool) -> None:
    results = {}
    for gate in PROTOCOL["gate_runs"]:
        train(gate, "gate", recover)
        if gate.get("reference_run_dir"):
            results[gate["condition"]] = {"reference_run_dir": gate["reference_run_dir"],
                                          **compare_replay(Path(gate["run_dir"]), Path(gate["reference_run_dir"]))}
    result = {"checked_at": now(), "protocol_hash": PROTOCOL["protocol_hash"], "training_source_sha256": training_source_hashes(),
              "gates": results, "gate_passed": bool(results) and all(r["identical"] for r in results.values())}
    GATE_CHECK.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def run_gates(recover: bool) -> None:
    import torch
    if "gate_check" in PROTOCOL:
        run_protocol_gates(recover)
        return
    gates = {g["condition"]: g for g in PROTOCOL["gate_runs"]}
    for name in ("gate_psn_replay", "gate_lpsn_dense_learned_bias"):
        train(gates[name], "gate", recover)
    replay = Path(gates["gate_psn_replay"]["run_dir"])
    reference = NATIVE / "dvs_gesture" / "psn" / "T32" / "seed_42"
    a = [strip(json.loads(x)) for x in (replay / "metrics.jsonl").read_text().splitlines() if x.strip()]
    b = [strip(json.loads(x)) for x in (reference / "metrics.jsonl").read_text().splitlines() if x.strip()]
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    ca = torch.load(replay / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    cb = torch.load(reference / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    same_weights = (ca["epoch"] == cb["epoch"] and ca["model_state_dict"].keys() == cb["model_state_dict"].keys()
                    and all(torch.equal(ca["model_state_dict"][k], cb["model_state_dict"][k]) for k in ca["model_state_dict"]))
    control = Path(gates["gate_lpsn_dense_learned_bias"]["run_dir"])
    c = [strip(json.loads(x)) for x in (control / "metrics.jsonl").read_text().splitlines() if x.strip()]
    ctrl_first_diff = next((i for i, (x, y) in enumerate(zip(c, a)) if x["validation"] != y["validation"]), None)
    rc = json.loads((control / "train_result.json").read_text())
    rr = json.loads((replay / "train_result.json").read_text())
    result = {
        "checked_at": now(),
        "replay_epochs": len(a), "reference_epochs": len(b),
        "replay_metrics_identical": len(a) == len(b) and first_diff is None,
        "replay_first_differing_epoch_index": first_diff,
        "replay_selected_weights_identical": bool(same_weights),
        "replay_selected_epoch": ca["epoch"], "reference_selected_epoch": cb["epoch"],
        "gate_passed": len(a) == len(b) and first_diff is None and bool(same_weights),
        "positive_control": {"epochs": len(c), "first_epoch_index_with_different_validation_metrics": ctrl_first_diff,
                             "best_epoch": rc["best_epoch"], "best_validation_macro_f1": rc["best_validation_value"],
                             "replay_best_epoch": rr["best_epoch"], "replay_best_validation_macro_f1": rr["best_validation_value"]},
    }
    (EVIDENCE / "gate_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="1")
    parser.add_argument("--gates", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--pause-after-block", metavar="DATASET", help="a dataset of the protocol's dataset order")
    args = parser.parse_args()
    load_protocol()
    if args.pause_after_block is not None and args.pause_after_block not in QUEUE_DATASETS:
        parser.error(f"argument --pause-after-block: invalid choice: {args.pause_after_block!r} "
                     f"(choose from {', '.join(map(repr, QUEUE_DATASETS))})")
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.gates:
        run_gates(args.recover)
    elif args.evaluate:
        for dataset in QUEUE_DATASETS:
            evaluate_dataset(dataset)
    else:
        if not GATE_CHECK.exists() or not json.loads(GATE_CHECK.read_text())["gate_passed"]:
            raise SystemExit(f"{GATE_CHECK.name} missing or failed; refusing to launch study runs")
        run_worker(args.worker, args.recover, args.pause_after_block)


if __name__ == "__main__":
    main()
