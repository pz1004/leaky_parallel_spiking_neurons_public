"""Characterize the float64 spike differences of one checkpoint (CIFAR10-DVS, T=32, seed 512) found by
equivalence_float64_all.py: per-layer propagated and layer-isolated mismatches, and the distance of the A2
pre-threshold logit to threshold at the isolated mismatches. Writes evidence/equivalence/float64_case.json.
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
from scripts.equivalence.verify_a2_lif_equivalence import (OUT, LPSpikingNeuron, _load_checkpoint, build_dataset,  # noqa: E402
                                                           config_for, forward_capture, functional, layer,
                                                           neuron_modules, nn, seed_everything, stratified_batches,
                                                           torch, transform_to_lif, utc_now)


def main() -> None:
    dataset, T, seed = "cifar10_dvs", 32, 512
    cfg, _ = config_for(dataset, "lpsn_a2_soft", seed, t=T)
    cfg = replace(cfg, device="cuda:0", num_workers=0, frame_cache_root=str(FRAME_CACHE), cache_frames=True)
    base, _, _ = _load_checkpoint(cfg)
    ds, _ = build_dataset(cfg, "val")
    idx = stratified_batches(ds, None)[0][:4]
    x = torch.stack([ds[i][0] for i in idx], dim=0).cuda().double()
    y = torch.tensor([int(ds[i][1]) for i in idx]).cuda()
    caps = []
    for impl in ("a2", "lif"):
        net = copy.deepcopy(base)
        if impl == "lif":
            net = transform_to_lif(net)
        net = net.double().cuda().train()
        for m in net.modules():
            if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.Dropout, layer.Dropout)):
                m.eval()
        seed_everything(8675309)
        spikes, ins, grads, out = forward_capture(net, x.clone().requires_grad_(True), y)
        caps.append((net, [a.detach() for a in spikes], [a.detach() for a in ins]))
    (na, sa, ia), (nb, sb, ib) = caps
    a2_layers = [m for m in na.modules() if isinstance(m, LPSpikingNeuron)]
    lif_layers = neuron_modules(nb)
    report = []
    with torch.no_grad():
        for li, layer_in in enumerate(ia):
            prop = int(torch.count_nonzero(sa[li] != sb[li]))
            node = lif_layers[li]
            functional.reset_net(node); node.train()
            y_iso = node(layer_in)
            functional.reset_net(node)
            iso_mask = y_iso != sa[li]
            iso = int(iso_mask.sum())
            entry = {"layer": li, "propagated": prop, "isolated": iso, "spikes": int(sa[li].numel())}
            if iso:
                logits = a2_layers[li].forward_logits(layer_in, include_bias=True)
                entry["abs_logit_at_isolated"] = [float(v) for v in logits[iso_mask].abs().flatten()[:10]]
            report.append(entry)
    result = {"created_at": utc_now(), "dataset": dataset, "T": T, "seed": seed, "examples": len(idx), "layers": report}
    (OUT / "float64_case.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
