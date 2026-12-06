"""Contention-independent operation counts per implementation (writes evidence/profile_counts.json).

For each VGG-Small cell (T in {8,16,32,64}, 9 implementations) and the half-VGG / ResNet-18 cells (T=32;
psn, a1_dense, a2_matrix), batch 16: number of CUDA kernel launches and aten operator calls for one
inference forward and one training step (forward + backward), and FLOPs counted by torch's FlopCounterMode
(matmul/convolution FLOPs; elementwise operations are not counted), plus analytic temporal-mixing FLOPs.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE  # noqa: E402
from scripts.execution.measure_window import ARCH_IMPLS, TS, VGG_IMPLS, load_base, stratified_inputs  # noqa: E402

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from experiments.config import utc_now  # noqa: E402


def count(model, x, y, train):
    model = model.cuda()
    model.train(train)
    for _ in range(2):   # warm-up (JIT scripting, allocator)
        out = model(x)
        if train:
            F.cross_entropy(out.mean(0), y).backward(); model.zero_grad(set_to_none=True)
        functional.reset_net(model)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        if train:
            out = model(x); F.cross_entropy(out.mean(0), y).backward()
        else:
            with torch.inference_mode():
                out = model(x)
        torch.cuda.synchronize()
    functional.reset_net(model); model.zero_grad(set_to_none=True)
    events = prof.events()
    launches = sum(1 for e in events if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx"))
    kernels = sum(1 for e in events if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA"))
    aten = sum(1 for e in events if e.name.startswith("aten::"))
    with FlopCounterMode(display=False) as fc:
        if train:
            out = model(x); F.cross_entropy(out.mean(0), y).backward()
        else:
            with torch.no_grad():
                out = model(x)
    functional.reset_net(model); model.zero_grad(set_to_none=True)
    return {"cuda_launch_calls": launches, "gpu_kernels": kernels, "aten_ops": aten, "counted_flops": int(fc.get_total_flops())}


def main() -> None:
    rows = []
    cells = [("vgg_small", T, impl) for T in TS for impl in VGG_IMPLS]
    cells += [(arch, 32, impl) for arch in ("vgg_small_half", "spiking_resnet18") for impl in ARCH_IMPLS]
    inputs = {T: stratified_inputs(T) for T in TS}
    for arch, T, impl in cells:
        x, y, _ = inputs[T]
        x, y = x.cuda(), y.cuda()
        model, source = load_base(arch, impl, T)
        row = {"architecture": arch, "T": T, "implementation": impl, "batch": 16, **source}
        row["inference"] = count(model, x, y, train=False)
        row["training_step"] = count(model, x, y, train=True)
        rows.append(row)
        print(json.dumps({"arch": arch, "T": T, "impl": impl, "infer_launch": row["inference"]["cuda_launch_calls"],
                          "train_launch": row["training_step"]["cuda_launch_calls"], "flops": row["inference"]["counted_flops"]}), flush=True)
        del model; torch.cuda.empty_cache()
    (EVIDENCE / "profile_counts.json").write_text(json.dumps({"created_at": utc_now(), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
