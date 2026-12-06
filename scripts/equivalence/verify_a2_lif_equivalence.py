"""Extended verification of fixed-A2 <-> recurrent detached-soft-reset LIF equivalence (and A1 <-> no-reset LIF).

Neuron level (CPU/GPU, float64 and float32), T in {8,16,32,64}, input regimes mixed / nonnegative / subthreshold /
near-threshold / captured real layer inputs: spike mismatches, max |dH| against an explicit recurrent reference,
input-gradient max-abs and relative-L2 errors; negative control: non-detached reset (spikes equal, gradients differ).
Network level: 20 A2 checkpoints (CIFAR10-DVS, DVS-Gesture; 5 seeds; T=16,32) vs the same weights with recurrent
detached-soft-reset LIF; 4 class-stratified validation batches; neuron training paths, BN/dropout eval; per-layer
spike agreement (propagated and layer-isolated), input-frame, per-layer neuron-input and parameter gradients.
Writes evidence/equivalence/{neuron_level,network_level,summary}.json.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, FRAME_CACHE, SEEDS  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from spikingjelly.activation_based import functional, layer, neuron, surrogate  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import seed_everything  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402
from lpsn_variants import build_lpsn_neuron  # noqa: E402
from scripts.main_study.measure_gpu_energy import config_for  # noqa: E402
from scripts.execution.benchmark_implementations import RetainedCorrectionA2  # noqa: E402

OUT = EVIDENCE / "equivalence"
VTH = 1.0


def lif(detach_reset: bool = True):
    return neuron.LIFNode(tau=2.0, decay_input=True, v_threshold=VTH, v_reset=None, detach_reset=detach_reset,
                          surrogate_function=surrogate.ATan(alpha=2.0), step_mode="m", backend="torch")


class RecurrentReference(nn.Module):
    """Explicit loop: H[t]=lam*V[t-1]+g*X[t]; S=Theta(H-Vth) (ATan surrogate); V=H-Vth*stopgrad(S) (or no reset)."""
    def __init__(self, reset: bool):
        super().__init__()
        self.use_reset, self.sg = reset, surrogate.ATan(alpha=2.0)
        self.lam, self.g = 0.5, 0.5
        self.last_h = None

    def forward(self, x):
        v = torch.zeros_like(x[0])
        spikes, hs = [], []
        for t in range(x.shape[0]):
            h = self.lam * v + self.g * x[t]
            s = self.sg(h - VTH)
            v = h - VTH * s.detach() if self.use_reset else h
            spikes.append(s); hs.append(h.detach())
        self.last_h = torch.stack(hs)
        return torch.stack(spikes)


def cmp(a, b):
    d = (a.double() - b.double())
    return {"max_abs": float(d.abs().max()), "relative_l2": float(d.norm() / a.double().norm().clamp_min(1e-30)),
            "different": int(torch.count_nonzero(d)), "elements": a.numel()}


def inputs(T, pattern, dtype, captured):
    torch.manual_seed(1729 + T + {"mixed": 0, "nonnegative": 1, "subthreshold": 2, "near_threshold": 3, "captured": 4}[pattern])
    if pattern == "captured":
        x = captured[T].to(dtype)
        return x
    x = torch.randn(T, 4, 8, 6, dtype=dtype)
    return {"mixed": x * 1.7 + 1.2, "nonnegative": x.abs() * 2.5, "subthreshold": x * 0.15,
            "near_threshold": 1.0 + 0.05 * x}[pattern]


def run_node(node, x, weight, train=True):
    node.train(train)
    inp = x.clone().requires_grad_(True)
    y = node(inp)
    g = torch.autograd.grad((y * weight).sum(), inp)[0] if train else None
    functional.reset_net(node)
    return y.detach(), (g.detach() if g is not None else None)


def neuron_level(captured) -> list[dict]:
    records = []
    for dtype, tol in ((torch.float64, (1e-11, 1e-10)), (torch.float32, (1e-5, 1e-4))):
        for T in (8, 16, 32, 64):
            for pattern in ("mixed", "nonnegative", "subthreshold", "near_threshold", "captured"):
                if pattern == "captured" and T not in captured:
                    continue
                x = inputs(T, pattern, dtype, captured)
                weight = torch.randn_like(x)
                a2 = build_lpsn_neuron(T=T, variant="lpsn_a2_soft").to(dtype)
                with torch.no_grad():
                    a2.log_tau.fill_(math.log(2.0))
                ref_y, ref_g = run_node(a2, x, weight)
                membrane = a2.forward_logits(x, include_bias=False).detach()
                impl = {"a2_retained": RetainedCorrectionA2(copy.deepcopy(a2)), "lif_soft_detached_train": lif().to(dtype),
                        "recurrent_reference_detached": RecurrentReference(True), "lif_soft_not_detached_negative_control": lif(False).to(dtype)}
                for name, node in impl.items():
                    y, g = run_node(node, x, weight)
                    rec = {"dtype": str(dtype).split(".")[1], "T": T, "pattern": pattern, "reference": "a2_matrix_correction",
                           "implementation": name, "spike_fraction": float(ref_y.mean()), "spikes": cmp(ref_y, y),
                           "input_gradient": cmp(ref_g, g), "spikes_exact": bool(torch.equal(ref_y, y)),
                           "gradient_within_tolerance": bool(torch.allclose(ref_g, g, atol=tol[0], rtol=tol[1])),
                           "tolerance": {"atol": tol[0], "rtol": tol[1]}}
                    if name == "recurrent_reference_detached":
                        rec["max_abs_membrane_difference"] = float((membrane - node.last_h).abs().max())
                    records.append(rec)
                # eval-mode (inference fast path) spikes of SpikingJelly LIF
                node = lif().to(dtype).eval()
                with torch.no_grad():
                    y = node(x.clone()); functional.reset_net(node)
                records.append({"dtype": str(dtype).split(".")[1], "T": T, "pattern": pattern, "reference": "a2_matrix_correction",
                                "implementation": "lif_soft_detached_eval_path", "spikes": cmp(ref_y, y),
                                "spikes_exact": bool(torch.equal(ref_y, y)), "gradient_within_tolerance": None})
                # A1 vs recurrent no-reset LIF
                a1 = build_lpsn_neuron(T=T, variant="lpsn_a1_lif_init").to(dtype)
                with torch.no_grad():
                    a1.log_tau.fill_(math.log(2.0))
                y1, g1 = run_node(a1, x, weight)
                y2, g2 = run_node(RecurrentReference(False), x, weight)
                records.append({"dtype": str(dtype).split(".")[1], "T": T, "pattern": pattern, "reference": "a1_dense",
                                "implementation": "recurrent_no_reset_reference", "spikes": cmp(y1, y2), "input_gradient": cmp(g1, g2),
                                "spikes_exact": bool(torch.equal(y1, y2)),
                                "gradient_within_tolerance": bool(torch.allclose(g1, g2, atol=tol[0], rtol=tol[1]))})
    return records


def capture_layer_inputs() -> dict:
    """Real pre-activations entering the third LP-SN layer of CIFAR10-DVS A2 checkpoints (seed 42) at T=16/32."""
    out = {}
    for T in (16, 32):
        cfg, _ = config_for("cifar10_dvs", "lpsn_a2_soft", 42, t=T)
        cfg = replace(cfg, device="cpu", num_workers=0, frame_cache_root=str(FRAME_CACHE))
        model, _, _ = _load_checkpoint(cfg)
        ds, _ = build_dataset(cfg, "val")
        frames = torch.stack([ds[i][0] for i in range(2)], dim=0)  # model input [B,T,2,H,W]
        neurons = [m for m in model.modules() if isinstance(m, LPSpikingNeuron)]
        store = {}
        handle = neurons[2].register_forward_pre_hook(lambda mod, args: store.__setitem__("x", args[0].detach().clone()))
        with torch.no_grad():
            model(frames)
            functional.reset_net(model)
        handle.remove()
        x = store["x"]
        out[T] = x.reshape(T, -1)[:, :4096].double().reshape(T, 4, 32, 32)
    return out


def stratified_batches(ds, k, n_batches=4, batch=8):
    by_class = {}
    for i, r in enumerate(ds.records):
        by_class.setdefault(int(r["label"]), []).append(i)
    order = []
    j = 0
    while len(order) < n_batches * batch:
        for c in sorted(by_class):
            if j < len(by_class[c]) and len(order) < n_batches * batch:
                order.append(by_class[c][j])
        j += 1
    return [order[b * batch:(b + 1) * batch] for b in range(n_batches)]


def transform_to_lif(model):
    for name, child in list(model.named_children()):
        if isinstance(child, LPSpikingNeuron):
            setattr(model, name, lif())
        else:
            transform_to_lif(child)
    return model


def neuron_modules(model):
    return [m for m in model.modules() if isinstance(m, (LPSpikingNeuron, neuron.LIFNode))]


def forward_capture(model, x, y):
    spikes, inputs_, grads = [], [], []
    hooks = []
    for m in neuron_modules(model):
        def pre(mod, args):
            t = args[0]
            if t.requires_grad:
                t.retain_grad()
            inputs_.append(t)
        def post(mod, args, out):
            spikes.append(out.detach().clone())
        hooks += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    out = model(x)
    loss = F.cross_entropy(out.mean(0), y)
    loss.backward()
    for h in hooks:
        h.remove()
    grads = [t.grad.detach().clone() if t.grad is not None else None for t in inputs_]
    return spikes, [t.detach().clone() for t in inputs_], grads, out.detach()


def network_level() -> list[dict]:
    partial = OUT / "network_level_partial.jsonl"
    records = [json.loads(x) for x in partial.read_text().splitlines()] if partial.exists() else []
    done = {(r["dataset"], r["T"], r["seed"]) for r in records}
    for dataset in ("cifar10_dvs", "dvs_gesture"):
        for T in (16, 32):
            for seed in SEEDS:
                if (dataset, T, seed) in done:
                    continue
                new_records = []
                cfg, _ = config_for(dataset, "lpsn_a2_soft", seed, t=T)
                cfg = replace(cfg, device="cuda:0", num_workers=0, frame_cache_root=str(FRAME_CACHE), cache_frames=True)
                base, _, _ = _load_checkpoint(cfg)
                ds, _ = build_dataset(cfg, "val")
                batches = stratified_batches(ds, None)
                for b_index, idx in enumerate(batches):
                    items = [ds[i] for i in idx]
                    x = torch.stack([it[0] for it in items], dim=0).cuda()   # model input [B,T,2,H,W]
                    yl = torch.tensor([int(it[1]) for it in items]).cuda()
                    dtypes = [torch.float32] + ([torch.float64] if (b_index == 0 and seed == 42) else [])
                    for dtype in dtypes:
                        nets, res = [], []
                        xs = x if dtype == torch.float32 else x[:4]
                        ys = yl if dtype == torch.float32 else yl[:4]
                        for impl in ("a2", "lif"):
                            net = copy.deepcopy(base)
                            if impl == "lif":
                                net = transform_to_lif(net)
                            net = net.to(dtype).cuda().train()
                            for m in net.modules():
                                if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.Dropout, layer.Dropout)):
                                    m.eval()
                            seed_everything(8675309)
                            xin = xs.to(dtype).clone().requires_grad_(True)
                            net.zero_grad(set_to_none=True)
                            spikes, ins, grads, out = forward_capture(net, xin, ys)
                            params = torch.cat([p.grad.detach().flatten() for n, p in sorted(net.named_parameters()) if p.grad is not None]).cpu()
                            res.append(([a.cpu() for a in spikes], [a.cpu() for a in ins], [g.cpu() if g is not None else None for g in grads],
                                        out.cpu(), xin.grad.detach().cpu(), params))
                            functional.reset_net(net); net.zero_grad(set_to_none=True)
                            del xin, spikes, ins, grads, out
                            nets.append(net.cpu())
                            torch.cuda.empty_cache()
                        (sa, ia, ga, oa, xa, pa), (sb, ib, gb, ob, xb, pb) = res
                        per_layer = [int(torch.count_nonzero(a != b)) for a, b in zip(sa, sb)]
                        isolated = []
                        lif_layers = neuron_modules(nets[1])
                        with torch.no_grad():
                            for li, layer_in in enumerate(ia):
                                node = lif_layers[li].cuda()
                                functional.reset_net(node)
                                node.train()
                                y_iso = node(layer_in.cuda()).cpu()
                                functional.reset_net(node)
                                isolated.append(int(torch.count_nonzero(y_iso != sa[li])))
                        grad_layers = [cmp(a, b) for a, b in zip(ga, gb) if a is not None and b is not None]
                        new_records.append({"dataset": dataset, "T": T, "seed": seed, "batch_index": b_index,
                                        "dtype": str(dtype).split(".")[1], "examples": int(xs.shape[0]),
                                        "propagated_spike_mismatches_per_layer": per_layer,
                                        "isolated_spike_mismatches_per_layer": isolated,
                                        "spikes_per_layer": [a.numel() for a in sa],
                                        "output_exact": bool(torch.equal(oa, ob)),
                                        "input_frame_gradient": cmp(xa, xb),
                                        "neuron_input_gradient_max_relative_l2": max(g["relative_l2"] for g in grad_layers),
                                        "neuron_input_gradient_max_abs": max(g["max_abs"] for g in grad_layers),
                                        "parameter_gradient": cmp(pa, pb)})
                        del nets, res
                        torch.cuda.empty_cache()
                with partial.open("a") as handle:
                    for r in new_records:
                        handle.write(json.dumps(r) + "\n")
                records.extend(new_records)
                print(json.dumps({"dataset": dataset, "T": T, "seed": seed, "done": True}), flush=True)
    return records


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    if (OUT / "neuron_level.json").exists():
        nl = json.loads((OUT / "neuron_level.json").read_text())["records"]
    else:
        captured = capture_layer_inputs()
        nl = neuron_level(captured)
        (OUT / "neuron_level.json").write_text(json.dumps({"created_at": utc_now(), "records": nl}, indent=1))
    net = network_level()
    (OUT / "network_level.json").write_text(json.dumps({"created_at": utc_now(), "records": net}, indent=1))
    pos = [r for r in nl if r["implementation"] not in ("lif_soft_not_detached_negative_control",)]
    neg = [r for r in nl if r["implementation"] == "lif_soft_not_detached_negative_control"]
    f32 = [r for r in net if r["dtype"] == "float32"]
    f64 = [r for r in net if r["dtype"] == "float64"]
    summary = {
        "neuron_level_cases": len(pos),
        "neuron_level_spikes_exact": sum(r["spikes_exact"] for r in pos),
        "neuron_level_gradient_cases": sum(1 for r in pos if r.get("gradient_within_tolerance") is not None),
        "neuron_level_gradient_within_tolerance": sum(1 for r in pos if r.get("gradient_within_tolerance")),
        "neuron_level_max_gradient_relative_l2_float64": max(r["input_gradient"]["relative_l2"] for r in pos if r["dtype"] == "float64" and "input_gradient" in r),
        "neuron_level_max_gradient_relative_l2_float32": max(r["input_gradient"]["relative_l2"] for r in pos if r["dtype"] == "float32" and "input_gradient" in r),
        "neuron_level_max_membrane_difference": max(r.get("max_abs_membrane_difference", 0.0) for r in pos),
        "negative_control_cases": len(neg),
        "negative_control_spikes_exact": sum(r["spikes_exact"] for r in neg),
        "negative_control_gradient_failures": sum(1 for r in neg if not r["gradient_within_tolerance"]),
        "negative_control_min_gradient_relative_l2_nonsubthreshold": min(r["input_gradient"]["relative_l2"] for r in neg if r["spike_fraction"] > 0),
        "network_records_float32": len(f32), "network_records_float64": len(f64),
        "network_examples": sum(r["examples"] for r in f32),
        "network_propagated_spike_mismatches": sum(sum(r["propagated_spike_mismatches_per_layer"]) for r in f32),
        "network_isolated_spike_mismatches": sum(sum(r["isolated_spike_mismatches_per_layer"]) for r in f32),
        "network_spikes_compared": sum(sum(r["spikes_per_layer"]) for r in f32),
        "network_outputs_exact": sum(r["output_exact"] for r in f32),
        "network_max_input_frame_gradient_relative_l2_float32": max(r["input_frame_gradient"]["relative_l2"] for r in f32),
        "network_max_neuron_input_gradient_relative_l2_float32": max(r["neuron_input_gradient_max_relative_l2"] for r in f32),
        "network_max_parameter_gradient_relative_l2_float32": max(r["parameter_gradient"]["relative_l2"] for r in f32),
        "network_max_input_frame_gradient_relative_l2_float64": max((r["input_frame_gradient"]["relative_l2"] for r in f64), default=None),
        "network_max_parameter_gradient_relative_l2_float64": max((r["parameter_gradient"]["relative_l2"] for r in f64), default=None),
        "network_float64_spike_mismatches": sum(sum(r["propagated_spike_mismatches_per_layer"]) for r in f64),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
