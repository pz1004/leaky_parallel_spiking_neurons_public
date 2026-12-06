"""Idle-GPU measurement window: latency, throughput, energy, memory and training-step cost under one protocol.

Cells: VGG-Small CIFAR10-DVS seed-42 checkpoints at T in {8,16,32,64} x 9 implementations x B in {1,16},
plus half-VGG and ResNet-18 (T=32) x {psn, a1_dense, a2_matrix} x B. Class-stratified fixed validation inputs
(the 16 records of manifests/measurement_inputs.json: one per class and a second record of six classes; B=1 cycles
through them), framed on the fly for each T.
5 rounds, randomized cell order per round; each visit: >=10 warm-up calls, timed inference block of >=5 s and
>=20 calls (latency, throughput, J/inference, J/sample, net-of-idle J, peak memory, SM clock, temperature), then
2+5 zero-learning-rate Adam steps (forward/backward/optimizer times, step peak memory; state restored).
Preflight: PAUSE flag set, no training process, no foreign GPU compute process, exclusive GPU lock, idle energy.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import ctypes
import fcntl
import hashlib
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import ARCHITECTURE_RUNS, COMPONENT_RUNS, EVIDENCE, MANIFESTS, NATIVE  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from spikingjelly.activation_based import functional, layer, neuron, surrogate  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import environment_summary, file_sha256, load_config, utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import seed_everything  # noqa: E402
from experiments.neurons import FixedTemporalOperator  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402
from scripts.execution.benchmark_implementations import ElementwiseDiagonal, RetainedCorrectionA2  # noqa: E402

TS = (8, 16, 32, 64)
VGG_IMPLS = ("psn", "a1_dense", "a1_cached", "lif_no_reset", "a2_matrix", "a2_retained", "lif_soft_detached",
             "diagonal_dense", "diagonal_elementwise")
ARCH_IMPLS = ("psn", "a1_dense", "a2_matrix")
INPUTS = MANIFESTS / "measurement_inputs.json"     # recorded measurement inputs, read by stratified_inputs


@torch.jit.script
def _eval_no_reset_decay_input(x_seq: torch.Tensor, v: torch.Tensor, v_threshold: float, tau: float):
    spike_seq = torch.zeros_like(x_seq)
    for t in range(x_seq.shape[0]):
        v = v + (x_seq[t] - v) / tau
        spike_seq[t] = (v >= v_threshold).to(x_seq)
    return spike_seq, v


class NoResetLIF(neuron.LIFNode):
    """Recurrent LIF matched to A1: tau=2, decay_input, ATan(2), membrane never reset."""
    def __init__(self):
        super().__init__(tau=2.0, decay_input=True, v_threshold=1.0, v_reset=None, detach_reset=True,
                         surrogate_function=surrogate.ATan(alpha=2.0), step_mode="m", backend="torch")

    def neuronal_reset(self, spike):
        return

    def multi_step_forward(self, x_seq):
        if self.training:
            return super().multi_step_forward(x_seq)
        self.v_float_to_tensor(x_seq[0])
        spike_seq, self.v = _eval_no_reset_decay_input(x_seq, self.v, self.v_threshold, self.tau)
        return spike_seq


class CachedKernelA1(nn.Module):
    """A1 with the fixed temporal matrix and bias materialized once (same operations otherwise)."""
    def __init__(self, original: LPSpikingNeuron):
        super().__init__()
        with torch.no_grad():
            self.register_buffer("weight", original.effective_weight().detach().clone())
            self.register_buffer("bias", original.effective_bias().detach().clone())
        self.surrogate_function = copy.deepcopy(original.surrogate_function)
        self.T = original.T
        self.step_mode = "m"

    def forward(self, x):
        membrane = (self.weight @ x.reshape(x.shape[0], -1)).reshape(x.shape)
        shape = (self.T,) + (1,) * (membrane.dim() - 1)
        return self.surrogate_function(membrane + self.bias.view(shape))


def lif_soft_detached():
    return neuron.LIFNode(tau=2.0, decay_input=True, v_threshold=1.0, v_reset=None, detach_reset=True,
                          surrogate_function=surrogate.ATan(alpha=2.0), step_mode="m", backend="torch")


def transform(model, implementation, T):
    for name, child in list(model.named_children()):
        if isinstance(child, LPSpikingNeuron):
            if implementation == "a1_cached":
                setattr(model, name, CachedKernelA1(child))
            elif implementation == "lif_no_reset":
                setattr(model, name, NoResetLIF())
            elif implementation == "a2_retained":
                setattr(model, name, RetainedCorrectionA2(child))
            elif implementation == "lif_soft_detached":
                setattr(model, name, lif_soft_detached())
            elif implementation in ("diagonal_dense", "diagonal_elementwise"):
                op = FixedTemporalOperator(T, "fixed_diagonal")
                setattr(model, name, op if implementation == "diagonal_dense" else ElementwiseDiagonal(op))
        elif isinstance(child, FixedTemporalOperator) and implementation == "diagonal_elementwise":
            setattr(model, name, ElementwiseDiagonal(child))
        else:
            transform(child, implementation, T)
    return model


def base_checkpoint(arch, implementation, T):
    """Which trained checkpoint supplies the spatial weights for each implementation."""
    if implementation == "psn":
        model = "psn"
    elif implementation in ("a1_dense", "a1_cached", "lif_no_reset"):
        model = "lpsn_a1_lif_init"
    elif implementation in ("a2_matrix", "a2_retained", "lif_soft_detached"):
        model = "lpsn_a2_soft"
    else:
        model = "fixed_diagonal" if T == 32 else "lpsn_a1_lif_init"
    if arch == "vgg_small" and model == "fixed_diagonal":
        run = COMPONENT_RUNS / "cifar10_dvs" / "fixed_diagonal" / "T32" / "seed_42"
    elif arch == "vgg_small":
        run = NATIVE / "cifar10_dvs" / model / f"T{T}" / "seed_42"
    else:
        run = ARCHITECTURE_RUNS / "cifar10_dvs" / arch / model / "T32" / "seed_42"
    cfg = replace(load_config(run / "config.yml"), device="cuda:0", num_workers=0, cache_frames=False)
    return cfg, run


def load_base(arch, implementation, T):
    cfg, run = base_checkpoint(arch, implementation, T)
    checkpoint = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    from experiments.model import build_model
    net = build_model(architecture=cfg.architecture, neuron_name=cfg.model, time_steps=cfg.time_steps,
                      num_classes=10, image_size=cfg.image_size, neuron_params=cfg.model_params)
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    label = cfg.model if not (implementation.startswith("diagonal") and T != 32) else "lpsn_a1_lif_init(spatial)+fixed_diagonal"
    return transform(net, implementation, T).eval(), {"checkpoint": str(run / "checkpoint_best.pt"),
                                                      "checkpoint_sha256": file_sha256(run / "checkpoint_best.pt"),
                                                      "spatial_source": label}


class Meter:
    def __init__(self):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        assert self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self.handle)) == 0
        self.uuid = uuid

    def energy(self):
        v = ctypes.c_ulonglong()
        assert self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(v)) == 0
        return v.value

    def clock_temp(self):
        clk, tmp = ctypes.c_uint(), ctypes.c_uint()
        self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(clk))     # NVML_CLOCK_SM
        self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(tmp))
        return int(clk.value), int(tmp.value)


def stratified_inputs(T):
    """The 16 class-stratified CIFAR10-DVS validation inputs recorded in manifests/measurement_inputs.json, framed for T.

    The records are located by id in the validation split; the split hash, the labels and the hash of the input tensor
    for T must equal the recorded values."""
    recorded = json.loads(INPUTS.read_text())
    if (recorded["dataset"], recorded["split"]) != ("cifar10_dvs", "val"):
        raise RuntimeError(f"{INPUTS.name} must list CIFAR10-DVS validation records")
    cfg, _ = base_checkpoint("vgg_small", "psn", T)
    ds, split = build_dataset(cfg, "val")
    if split["split_hash"] != recorded["split_hash"]:
        raise RuntimeError(f"{INPUTS.name}: validation split hash {split['split_hash']} differs from {recorded['split_hash']}")
    position = {r["id"]: i for i, r in enumerate(ds.records)}
    missing = [i for i in recorded["ids"] if i not in position]
    if missing:
        raise RuntimeError(f"{INPUTS.name}: records not in the validation split: {missing}")
    chosen = [position[i] for i in recorded["ids"]]
    items = [ds[i] for i in chosen]
    x = torch.stack([it[0] for it in items])
    y = torch.tensor([int(it[1]) for it in items])
    meta = {"T": T, "indices": chosen, "ids": [ds.records[i]["id"] for i in chosen], "labels": y.tolist(),
            "tensor_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(), "split_hash": split["split_hash"]}
    if meta["labels"] != recorded["labels"]:
        raise RuntimeError(f"{INPUTS.name}: labels differ from the recorded labels")
    if meta["tensor_sha256"] != recorded["tensor_sha256"].get(str(T)):
        raise RuntimeError(f"{INPUTS.name}: input tensor hash for T={T} differs from the recorded value")
    return x, y, meta


def eval_equal(a, b, x, y):
    out = {}
    for name, net in (("a", a), ("b", b)):
        net = net.cuda().train()
        for m in net.modules():
            if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.Dropout, layer.Dropout)):
                m.eval()
        seed_everything(8675309)
        xin = x.cuda().clone().requires_grad_(True)
        o = net(xin); F.cross_entropy(o.mean(0), y.cuda()).backward()
        out[name] = (o.detach().cpu(), xin.grad.detach().cpu())
        functional.reset_net(net); net.zero_grad(set_to_none=True)
    (oa, ga), (ob, gb) = out["a"], out["b"]
    return {"outputs_equal": bool(torch.equal(oa, ob)), "input_gradient_equal": bool(torch.equal(ga, gb)),
            "input_gradient_max_abs": float((ga - gb).abs().max()),
            "input_gradient_rel_l2": float((ga - gb).norm() / ga.norm().clamp_min(1e-30))}


def train_step(model, optimizer, x, y):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    out = model(x); loss = F.cross_entropy(out.mean(0), y)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize(); t2 = time.perf_counter()
    optimizer.step(); functional.reset_net(model)
    torch.cuda.synchronize(); t3 = time.perf_counter()
    return {"forward_loss_ms": 1e3 * (t1 - t0), "backward_ms": 1e3 * (t2 - t1), "optimizer_reset_ms": 1e3 * (t3 - t2),
            "total_step_ms": 1e3 * (t3 - t0)}


def visit(model, x16, y16, batch, meter, seconds, min_calls, idle_w):
    model = model.cuda().eval()
    snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    inputs = [x16[i:i + 1].cuda() for i in range(16)] if batch == 1 else [x16.cuda()]
    labels = [y16[i:i + 1].cuda() for i in range(16)] if batch == 1 else [y16.cuda()]
    with torch.inference_mode():
        for i in range(10):
            model(inputs[i % len(inputs)]); functional.reset_net(model)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        e0 = meter.energy(); t0 = time.perf_counter(); calls = 0
        while calls < min_calls or time.perf_counter() - t0 < seconds:
            model(inputs[calls % len(inputs)]); functional.reset_net(model); calls += 1
            if calls % 5 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0; e1 = meter.energy()
        clk, tmp = meter.clock_temp()
        joules = (e1 - e0) / 1000.0
        infer = {"calls": calls, "seconds": elapsed, "latency_ms": 1e3 * elapsed / calls,
                 "throughput_samples_s": calls * batch / elapsed, "joules_per_inference": joules / calls,
                 "joules_per_sample": joules / (calls * batch),
                 "net_joules_per_sample": (joules - idle_w * elapsed) / (calls * batch),
                 "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20, "sm_clock_mhz": clk, "temperature_c": tmp}
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, layer.Dropout)):
            m.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=0.0) if params else None
    steps = []
    if optimizer is not None:
        xb, yb = inputs[0], labels[0]
        seed_everything(8090)
        for _ in range(2):
            train_step(model, optimizer, xb, yb)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        steps = [train_step(model, optimizer, xb, yb) for _ in range(5)]
        step_peak = torch.cuda.max_memory_allocated() / 2 ** 20
    else:
        step_peak = None
    unchanged = all(torch.equal(v.detach().cpu(), snapshot[n]) for n, v in model.named_parameters())
    model.load_state_dict(snapshot); functional.reset_net(model)
    del optimizer
    torch.cuda.empty_cache()
    return {"inference": infer, "steps": steps, "step_peak_allocated_mib": step_peak, "parameters_unchanged": unchanged}


DESKTOP = ("gnome-remote-desktop-daemon", "Xorg", "gnome-shell")


def foreign_compute_processes():
    """Compute processes other than this one and the idle desktop services (recorded in the protocol)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    mine = {str(os.getpid())}
    return [line for line in out.splitlines()
            if line.strip() and line.split(",")[0].strip() not in mine and not any(d in line for d in DESKTOP)]


def training_running():
    offenders = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"experiments.cli" in args and (b"train" in args or b"evaluate" in args):
            offenders.append(path.parent.name)
    return offenders


def idle_power(meter, seconds):
    torch.cuda.synchronize()
    e0 = meter.energy(); t0 = time.perf_counter()
    time.sleep(seconds)
    return (meter.energy() - e0) / 1000.0 / (time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--min-calls", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="smoke test: 2 cells, 1 round, 1 s, no preflight; not evidence")
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    out = EVIDENCE / ("measurement_dryrun" if args.dry_run else "measurement") / stamp
    out.mkdir(parents=True, exist_ok=False)
    lock = None
    if not args.dry_run:
        if not (EVIDENCE / "PAUSE").exists():
            raise SystemExit("PAUSE flag not set")
        if training_running():
            raise SystemExit(f"training/evaluation processes running: {training_running()}")
        if foreign_compute_processes():
            raise SystemExit(f"foreign GPU compute processes: {foreign_compute_processes()}")
        lock = (EVIDENCE / "gpu.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(8)
    meter = Meter()
    cells = [("vgg_small", T, impl, b) for T in TS for impl in VGG_IMPLS for b in (1, 16)]
    cells += [(arch, 32, impl, b) for arch in ("vgg_small_half", "spiking_resnet18") for impl in ARCH_IMPLS for b in (1, 16)]
    if args.dry_run:
        cells = [("vgg_small", 16, "a1_cached", 16), ("vgg_small", 16, "lif_no_reset", 1)]
        args.rounds, args.seconds, args.min_calls = 1, 1.0, 5
    protocol = {"created_at": utc_now(), "script_sha256": file_sha256(Path(__file__)), "environment": environment_summary(),
                "gpu_uuid": meter.uuid, "gpu_snapshot": subprocess.check_output(["nvidia-smi"], text=True),
                "cells": cells, "rounds": args.rounds, "warmup_calls": 10, "min_seconds": args.seconds,
                "min_calls": args.min_calls, "train_steps": {"warmup": 2, "timed": 5, "optimizer": "Adam lr=0"},
                "order_seed": "random.Random(20261122 + round)",
                "inputs": "the 16 CIFAR10-DVS validation records of manifests/measurement_inputs.json (one per class and a second record of six classes); B=1 cycles through the 16",
                "energy": "NVML cumulative counter (mJ); gross and net of the round's idle power", "dry_run": args.dry_run,
                "desktop_processes_allowed": list(DESKTOP)}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, default=str))
    shutil.copy2(__file__, out / "executed_source.py")
    inputs = {T: stratified_inputs(T) for T in sorted({c[1] for c in cells})}
    (out / "inputs.json").write_text(json.dumps({T: v[2] for T, v in inputs.items()}, indent=2))
    # equality checks (functional equivalence of the re-implementations used for timing)
    checks = []
    if not args.dry_run:
        for T in TS:
            x, y, _ = inputs[T]
            for ref, alt in (("a1_dense", "a1_cached"), ("a1_dense", "lif_no_reset"), ("a2_matrix", "a2_retained"),
                             ("a2_matrix", "lif_soft_detached"), ("diagonal_dense", "diagonal_elementwise")):
                a, _ = load_base("vgg_small", ref, T); b, _ = load_base("vgg_small", alt, T)
                checks.append({"T": T, "reference": ref, "implementation": alt, **eval_equal(a, b, x, y)})
                del a, b; torch.cuda.empty_cache()
        (out / "equality_checks.json").write_text(json.dumps(checks, indent=2))
    idle0 = idle_power(meter, 30.0 if not args.dry_run else 2.0)
    raw = out / "raw_blocks.jsonl"
    for r in range(args.rounds):
        idle = idle_power(meter, 10.0 if not args.dry_run else 1.0)
        order = list(cells)
        random.Random(20261122 + r).shuffle(order)
        for position, (arch, T, impl, batch) in enumerate(order):
            if not args.dry_run and foreign_compute_processes():
                raise SystemExit(f"foreign GPU compute process appeared: {foreign_compute_processes()}")
            model, source = load_base(arch, impl, T)
            x, y, meta = inputs[T]
            result = visit(model, x, y, batch, meter, args.seconds, args.min_calls, idle)
            result.update({"round": r, "position": position, "architecture": arch, "T": T, "implementation": impl,
                           "batch": batch, "idle_power_w": idle, "input_sha256": meta["tensor_sha256"], **source})
            with raw.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            print(json.dumps({"round": r, "arch": arch, "T": T, "impl": impl, "B": batch,
                              "ms": round(result["inference"]["latency_ms"], 3),
                              "J/sample": round(result["inference"]["joules_per_sample"], 4)}), flush=True)
            del model; torch.cuda.empty_cache()
    # summary: median and IQR across rounds
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    summary = []
    for arch, T, impl, batch in cells:
        sel = [r for r in rows if (r["architecture"], r["T"], r["implementation"], r["batch"]) == (arch, T, impl, batch)]
        def agg(values):
            values = sorted(values)
            q = statistics.quantiles(values, n=4) if len(values) >= 2 else [values[0]] * 3
            return {"median": statistics.median(values), "q1": q[0], "q3": q[2]}
        entry = {"architecture": arch, "T": T, "implementation": impl, "batch": batch, "rounds": len(sel)}
        for key in ("latency_ms", "throughput_samples_s", "joules_per_inference", "joules_per_sample", "net_joules_per_sample", "peak_allocated_mib"):
            entry[key] = agg([s["inference"][key] for s in sel])
        if sel and sel[0]["steps"]:
            for key in ("forward_loss_ms", "backward_ms", "optimizer_reset_ms", "total_step_ms"):
                entry[key] = agg([statistics.mean(st[key] for st in s["steps"]) for s in sel])
            entry["step_peak_allocated_mib"] = agg([s["step_peak_allocated_mib"] for s in sel])
        summary.append(entry)
    (out / "summary.json").write_text(json.dumps({"idle_power_w_start": idle0, "cells": summary}, indent=2))
    (out / "completion.json").write_text(json.dumps({"completed_at": utc_now(), "visits": len(rows),
                                                      "foreign_processes_at_end": foreign_compute_processes()}, indent=2))
    print("done", out)


if __name__ == "__main__":
    main()
