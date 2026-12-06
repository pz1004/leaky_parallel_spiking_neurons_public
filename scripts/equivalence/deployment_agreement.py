"""Inference agreement between fixed A2 and the same weights run as recurrent detached-soft-reset LIF (eval paths).

For the 20 A2 checkpoints (CIFAR10-DVS and DVS-Gesture, seeds 42..1024, T=16 and 32), runs the complete validation
split through A2 (matrix correction, eval mode) and through the LIF-converted network (SpikingJelly eval JIT path),
in float32, and records prediction agreement and output-spike agreement. Writes evidence/deployment_agreement.json.
GPU sharing is acceptable (no timing).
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
from scripts.common.paths import EVIDENCE, FRAME_CACHE, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional  # noqa: E402

from experiments.cli import _load_checkpoint  # noqa: E402
from experiments.config import utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import make_loader, seed_everything  # noqa: E402
from scripts.main_study.measure_gpu_energy import config_for  # noqa: E402
from scripts.equivalence.verify_a2_lif_equivalence import transform_to_lif  # noqa: E402


def main() -> None:
    torch.set_num_threads(8)
    records = []
    for dataset in ("cifar10_dvs", "dvs_gesture"):
        for T in (16, 32):
            for seed in SEEDS:
                cfg, _ = config_for(dataset, "lpsn_a2_soft", seed, t=T)
                cfg = replace(cfg, device="cuda:0", num_workers=4, frame_cache_root=str(FRAME_CACHE), cache_frames=True)
                seed_everything(seed)
                a2, _, _ = _load_checkpoint(cfg)
                lif = transform_to_lif(copy.deepcopy(a2)).cuda()
                a2.eval(); lif.eval()
                ds, _ = build_dataset(cfg, "val")
                same_pred = n = spike_diff = spikes = 0
                with torch.inference_mode():
                    for frames, labels, ids, stats in make_loader(ds, cfg, shuffle=False):
                        x = frames.cuda()
                        oa, ob = a2(x), lif(x)
                        functional.reset_net(a2); functional.reset_net(lif)
                        same_pred += int((oa.mean(0).argmax(-1) == ob.mean(0).argmax(-1)).sum())
                        n += x.shape[0]
                        spike_diff += int((oa != ob).sum()); spikes += oa.numel()
                records.append({"dataset": dataset, "T": T, "seed": seed, "examples": n, "prediction_agreement": same_pred / n,
                                "output_spike_mismatches": spike_diff, "output_spikes": spikes})
                print(json.dumps(records[-1]), flush=True)
                del a2, lif; torch.cuda.empty_cache()
    summary = {"checkpoints": len(records), "examples": sum(r["examples"] for r in records),
               "prediction_agreement_min": min(r["prediction_agreement"] for r in records),
               "examples_with_different_prediction": sum(round((1 - r["prediction_agreement"]) * r["examples"]) for r in records),
               "output_spike_mismatch_rate": sum(r["output_spike_mismatches"] for r in records) / sum(r["output_spikes"] for r in records)}
    (EVIDENCE / "deployment_agreement.json").write_text(json.dumps({"created_at": utc_now(), "summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
