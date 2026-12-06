"""Float64 network-level equivalence for all 20 A2 checkpoints (extends verify_a2_lif_equivalence.network_level,
which ran float64 only for seed 42). Same protocol: first stratified validation batch, first four examples,
neuron training paths, BN/dropout eval, A2 (matrix correction) versus the same weights as recurrent
detached-soft-reset LIF. Appends to evidence/equivalence/network_level_float64_all.jsonl and writes
evidence/equivalence/float64_all_summary.json. GPU sharing is acceptable (no timing).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["LPSN_READONLY_FRAME_CACHE"] = "1"

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import FRAME_CACHE  # noqa: E402
from scripts.equivalence.verify_a2_lif_equivalence import (OUT, SEEDS, _load_checkpoint, build_dataset, cmp,  # noqa: E402
                                                           config_for, forward_capture, functional, layer,
                                                           neuron_modules, nn, seed_everything, stratified_batches,
                                                           torch, transform_to_lif, utc_now)


def main() -> None:
    torch.set_num_threads(8)
    path = OUT / "network_level_float64_all.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {(r["dataset"], r["T"], r["seed"]) for r in records}
    for dataset in ("cifar10_dvs", "dvs_gesture"):
        for T in (16, 32):
            for seed in SEEDS:
                if (dataset, T, seed) in done:
                    continue
                cfg, _ = config_for(dataset, "lpsn_a2_soft", seed, t=T)
                cfg = replace(cfg, device="cuda:0", num_workers=0, frame_cache_root=str(FRAME_CACHE), cache_frames=True)
                base, _, _ = _load_checkpoint(cfg)
                ds, _ = build_dataset(cfg, "val")
                idx = stratified_batches(ds, None)[0][:4]
                items = [ds[i] for i in idx]
                x = torch.stack([it[0] for it in items], dim=0).cuda().double()
                y = torch.tensor([int(it[1]) for it in items]).cuda()
                res, nets = [], []
                for impl in ("a2", "lif"):
                    net = copy.deepcopy(base)
                    if impl == "lif":
                        net = transform_to_lif(net)
                    net = net.double().cuda().train()
                    for m in net.modules():
                        if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.Dropout, layer.Dropout)):
                            m.eval()
                    seed_everything(8675309)
                    xin = x.clone().requires_grad_(True)
                    net.zero_grad(set_to_none=True)
                    spikes, ins, grads, out = forward_capture(net, xin, y)
                    params = torch.cat([p.grad.detach().flatten() for n, p in sorted(net.named_parameters()) if p.grad is not None]).cpu()
                    res.append(([a.cpu() for a in spikes], [g.cpu() if g is not None else None for g in grads], out.cpu(),
                                xin.grad.detach().cpu(), params))
                    functional.reset_net(net); net.zero_grad(set_to_none=True)
                    del xin, spikes, ins, grads, out
                    nets.append(net.cpu())
                    torch.cuda.empty_cache()
                (sa, ga, oa, xa, pa), (sb, gb, ob, xb, pb) = res
                grad_layers = [cmp(a, b) for a, b in zip(ga, gb) if a is not None and b is not None]
                rec = {"dataset": dataset, "T": T, "seed": seed, "dtype": "float64", "examples": int(x.shape[0]),
                       "example_indices": [int(i) for i in idx],
                       "spike_mismatches": int(sum(int(torch.count_nonzero(a != b)) for a, b in zip(sa, sb))),
                       "spikes_compared": int(sum(a.numel() for a in sa)), "output_exact": bool(torch.equal(oa, ob)),
                       "input_frame_gradient": cmp(xa, xb),
                       "neuron_input_gradient_max_relative_l2": max(g["relative_l2"] for g in grad_layers),
                       "parameter_gradient": cmp(pa, pb)}
                with path.open("a") as handle:
                    handle.write(json.dumps(rec) + "\n")
                records.append(rec)
                print(json.dumps({k: rec[k] for k in ("dataset", "T", "seed", "spike_mismatches", "output_exact")}), flush=True)
                del nets, res, base
                torch.cuda.empty_cache()
    summary = {"created_at": utc_now(), "checkpoints": len(records), "examples": sum(r["examples"] for r in records),
               "spikes_compared": sum(r["spikes_compared"] for r in records),
               "spike_mismatches": sum(r["spike_mismatches"] for r in records),
               "outputs_exact": sum(r["output_exact"] for r in records),
               "max_input_frame_gradient_relative_l2": max(r["input_frame_gradient"]["relative_l2"] for r in records),
               "max_neuron_input_gradient_relative_l2": max(r["neuron_input_gradient_max_relative_l2"] for r in records),
               "max_parameter_gradient_relative_l2": max(r["parameter_gradient"]["relative_l2"] for r in records)}
    (OUT / "float64_all_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
