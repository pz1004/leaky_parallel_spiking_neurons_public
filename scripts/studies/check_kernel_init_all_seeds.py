"""Extend the kernel-initialized PSN condition check (prepare_kernel_init.checks, seeds 42 and 123 with the 11-class
model) to all five seeds and both datasets' class counts: with the same seed, the kernel-initialized network must start
from exactly A1's initial network (spatial weights, temporal matrix K, bias -V_th). CPU only; builds models with the
training code, no data. Writes evidence/kernel_init_condition_checks_all_seeds.json; the frozen
kernel_init_condition_checks.json is not changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, SEEDS  # noqa: E402

import torch  # noqa: E402

from experiments.config import utc_now  # noqa: E402
from experiments.engine import seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402

from scripts.studies.prepare_kernel_init import CONDITION  # noqa: E402

CLASSES = {"cifar10_dvs": 10, "dvs_gesture": 11}
T = 32


def check(seed: int, classes: int) -> dict:
    seed_everything(seed)
    a1 = build_model(architecture="vgg_small", neuron_name="lpsn_a1_lif_init", time_steps=T, num_classes=classes,
                     image_size=128, neuron_params={})
    seed_everything(seed)
    ki = build_model(architecture="vgg_small", neuron_name="lpsn_fixed_kernel_residual", time_steps=T, num_classes=classes,
                     image_size=128, neuron_params=CONDITION["psn_kernel_init"]["model_params"])
    sa, sk = a1.state_dict(), ki.state_dict()
    modules = dict(a1.named_modules())
    spatial = [k for k in sa if not any(s in k for s in ("log_tau", "alpha", "delta_W", "bias_", "beta"))
               and k in sk and not isinstance(modules.get(k.rsplit(".", 1)[0]), LPSpikingNeuron)]
    n_a1 = [m for m in a1.modules() if isinstance(m, LPSpikingNeuron)]
    n_ki = [m for m in ki.modules() if isinstance(m, LPSpikingNeuron)]
    return {"spatial_initial_weights_equal_to_A1": all(torch.equal(sa[k], sk[k]) for k in spatial),
            "spatial_tensors_compared": len(spatial),
            "initial_temporal_matrix_equal_to_A1_kernel": all(torch.equal(x.effective_weight().detach(), y.effective_weight().detach())
                                                              for x, y in zip(n_a1, n_ki)),
            "initial_bias_equal_to_A1": all(torch.equal(x.effective_bias().detach(), y.effective_bias().detach())
                                            for x, y in zip(n_a1, n_ki)),
            "neuron_layers": len(n_ki),
            "trainable_temporal_parameters_per_layer": [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in n_ki]}


def main() -> None:
    result = {f"{ds}/seed_{seed}": check(seed, classes) for ds, classes in CLASSES.items() for seed in SEEDS}
    ok = all(v["spatial_initial_weights_equal_to_A1"] and v["initial_temporal_matrix_equal_to_A1_kernel"] and v["initial_bias_equal_to_A1"]
             and all(t == T * T + T for t in v["trainable_temporal_parameters_per_layer"]) for v in result.values())
    (EVIDENCE / "kernel_init_condition_checks_all_seeds.json").write_text(
        json.dumps({"created_at": utc_now(), "all_passed": ok, "checks": result}, indent=1) + "\n")
    print("all passed:", ok)
    for k, v in result.items():
        print(k, {x: v[x] for x in ("spatial_initial_weights_equal_to_A1", "spatial_tensors_compared",
                                    "initial_temporal_matrix_equal_to_A1_kernel", "initial_bias_equal_to_A1")})
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
