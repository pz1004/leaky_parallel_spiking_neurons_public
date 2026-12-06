"""Freeze the kernel-initialization control before any of its runs start.

Condition psn_kernel_init: PSN's hypothesis class (dense free T x T matrix, learnable temporal bias) started at the
fixed LIF kernel K (tau=2, alpha=1/2) instead of PSN's Kaiming-uniform matrix. Implemented with the training code
as the LP-SN route W = K + Delta W with a dense, unpenalized residual initialized at zero and a learnable bias
initialized at -V_th. Writes 10 configs (VGG-Small, T=32, CIFAR10-DVS and DVS-Gesture, five seeds),
evidence/protocol_kernel_init.json, and evidence/kernel_init_condition_checks.json (CPU checks). Refuses to change
an existing frozen file. Follow-up design specified after the 40-run protocol, while its CIFAR10-DVS block was
training and after its DVS-Gesture block had been test-evaluated; the protocol records this timing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import DATASETS, EVIDENCE, SEEDS  # noqa: E402
from scripts.studies.prepare_controls import baseline_dirs, clean_per_sample, make_config  # noqa: E402

import torch  # noqa: E402

from experiments.config import file_sha256, stable_hash, utc_now  # noqa: E402
from experiments.engine import seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402

CONDITION = {"psn_kernel_init": dict(
    experiment_id="controls_psn_kernel_init", model="lpsn_fixed_kernel_residual",
    model_params={"residual_mask": "dense", "residual_l2": 0.0, "learnable_bias": True},
    description="PSN hypothesis class (dense free T x T matrix, learnable bias) initialized at the fixed LIF kernel "
                "K (tau=2, alpha=0.5, lambda=0.5) and bias -1: LP-SN route W = K + Delta W, dense Delta W initialized "
                "at zero, no residual penalty, learnable bias")}


def checks() -> dict:
    """CPU float64 checks of the condition against A1 and PSN semantics."""
    out = {}
    T = 32
    for seed in (42, 123):
        seed_everything(seed)
        a1 = build_model(architecture="vgg_small", neuron_name="lpsn_a1_lif_init", time_steps=T, num_classes=11,
                         image_size=128, neuron_params={})
        seed_everything(seed)
        ki = build_model(architecture="vgg_small", neuron_name="lpsn_fixed_kernel_residual", time_steps=T, num_classes=11,
                         image_size=128, neuron_params=CONDITION["psn_kernel_init"]["model_params"])
        sa, sk = a1.state_dict(), ki.state_dict()
        spatial = [k for k in sa if not any(s in k for s in ("log_tau", "alpha", "delta_W", "bias_", "beta"))
                   and k in sk and not isinstance(dict(a1.named_modules()).get(k.rsplit(".", 1)[0]), LPSpikingNeuron)]
        same_spatial = all(torch.equal(sa[k], sk[k]) for k in spatial)
        n_a1 = [m for m in a1.modules() if isinstance(m, LPSpikingNeuron)]
        n_ki = [m for m in ki.modules() if isinstance(m, LPSpikingNeuron)]
        w_equal = all(torch.equal(x.effective_weight().detach(), y.effective_weight().detach()) for x, y in zip(n_a1, n_ki))
        b_equal = all(torch.equal(x.effective_bias().detach(), y.effective_bias().detach()) for x, y in zip(n_a1, n_ki))
        trainable = [sum(p.numel() for n, p in m.named_parameters() if p.requires_grad) for m in n_ki]
        # float64: same forward as a free-matrix neuron with W = K + Delta W and learnable bias
        m = n_ki[0].double()
        with torch.no_grad():
            m.delta_W.normal_(0.0, 0.1); m.bias.normal_(-1.0, 0.1)
        x = torch.randn(T, 3, 5, dtype=torch.float64, requires_grad=True)
        W = (m.effective_weight()).detach().clone().requires_grad_(True)
        b = m.effective_bias().detach().clone().requires_grad_(True)
        ref = m.surrogate_function((W @ x.reshape(T, -1)).reshape(x.shape) + b.view(T, 1, 1))
        got = m(x)
        g = torch.randn_like(got)
        (got * g).sum().backward(); gx_got = x.grad.clone(); x.grad = None
        (ref * g).sum().backward(); gx_ref = x.grad.clone()
        out[f"seed_{seed}"] = {"spatial_initial_weights_equal_to_A1": bool(same_spatial), "spatial_tensors_compared": len(spatial),
                               "initial_temporal_matrix_equal_to_A1_kernel": bool(w_equal), "initial_bias_equal_to_A1": bool(b_equal),
                               "trainable_temporal_parameters_per_layer": trainable,
                               "forward_equal_free_matrix_float64": bool(torch.equal(got, ref)),
                               "input_gradient_max_abs_diff_float64": float((gx_got - gx_ref).abs().max()),
                               "delta_W_gradient_equals_W_gradient_float64": bool(torch.allclose(m.delta_W.grad, W.grad, rtol=0, atol=1e-12))}
    return out


def main() -> None:
    runs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            row = make_config(dataset, seed, CONDITION["psn_kernel_init"], "psn_kernel_init")
            row["condition"] = "psn_kernel_init"
            runs.append(row)
    assert len(runs) == 10
    baselines = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for name in ("psn", "a1", "fixed_kernel_residual"):
                run_dir = baseline_dirs(dataset, seed)[name]
                per_sample = clean_per_sample(run_dir)
                baselines.append({"name": name, "dataset": dataset, "seed": seed, "run_dir": str(run_dir),
                                  "checkpoint_sha256": file_sha256(run_dir / "checkpoint_best.pt"),
                                  "per_sample": str(per_sample), "per_sample_sha256": file_sha256(per_sample)})
    main_protocol = json.loads((EVIDENCE / "protocol.json").read_text())
    protocol = {
        "schema_version": 1, "created_at": utc_now(),
        "purpose": "initialization control: separates PSN's random initialization from the maintained LIF constraint",
        "relation_to_main_protocol": {"main_protocol_hash": main_protocol["protocol_hash"],
                                      "timing": "follow-up design specified after the 40-run protocol, while its CIFAR10-DVS block was training and after its DVS-Gesture block had been test-evaluated; motivated by the difference in initialization between PSN and A1"},
        "conditions": CONDITION,
        "recipe": main_protocol["recipe"],
        "runs": runs, "new_training_runs": len(runs), "gate_runs": [],
        "reused_baselines": baselines,
        "families": {"init_macro_f1": [dict(dataset=d, left=l, right=r) for d in DATASETS
                                       for l, r in (("psn_kernel_init", "psn"), ("a1", "psn_kernel_init"))]},
        "primary_metric": main_protocol["primary_metric"], "accuracy": "descriptive",
        "primary_test": "two-sided paired t-test on the five seed differences (df=4), Holm adjustment within the 4-contrast family",
        "secondary": main_protocol["secondary"],
        "descriptive": "psn_kernel_init versus fixed_kernel_residual (adds causality, frozen bias, penalty) and versus psn_frozen_bias / causal_psn",
        "disclosures": ["psn_kernel_init has PSN's trainable temporal parameters (1024 matrix entries and 32 biases per layer) but starts at K and -1",
                        "with the same seed it starts from exactly A1's initial network (identical spatial weights, temporal matrix K, bias -1); it differs from A1 only in that W and b are trainable",
                        "its spatial initial weights differ from PSN's for the same seed because PSN's temporal draws shift the random stream; data order is identical",
                        "LP-SN route: GEMM with W = K + Delta W plus separate bias add; Adam updates on Delta W equal updates on W, but floating-point operations differ from SpikingJelly PSN"],
        "run_order": "dvs_gesture block, then cifar10_dvs block; seed-major within blocks",
        "stopping_rule": "train all 10 runs with the unchanged recipe; test-evaluate a dataset only after its 5 trainings complete; no interim test reads; incomplete runs may only be restarted from scratch (deterministic)",
    }
    protocol["protocol_hash"] = stable_hash(protocol)
    path = EVIDENCE / "protocol_kernel_init.json"
    if path.exists():
        old = json.loads(path.read_text())
        a = {k: v for k, v in old.items() if k not in ("created_at", "protocol_hash")}
        b = {k: v for k, v in protocol.items() if k not in ("created_at", "protocol_hash")}
        if stable_hash(a) != stable_hash(b):
            raise RuntimeError("Refusing to change frozen protocol_kernel_init.json")
        print("protocol_kernel_init.json unchanged:", old["protocol_hash"])
    else:
        result = checks()
        (EVIDENCE / "kernel_init_condition_checks.json").write_text(json.dumps({"created_at": utc_now(), "checks": result}, indent=2))
        print(json.dumps(result, indent=1))
        ok = all(v["spatial_initial_weights_equal_to_A1"] and v["initial_temporal_matrix_equal_to_A1_kernel"] and v["initial_bias_equal_to_A1"]
                 and v["forward_equal_free_matrix_float64"] and v["delta_W_gradient_equals_W_gradient_float64"]
                 and all(t == 1056 for t in v["trainable_temporal_parameters_per_layer"]) for v in result.values())
        if not ok:
            raise SystemExit("condition checks failed; protocol not written")
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True, default=str))
        print("wrote", path, protocol["protocol_hash"])


if __name__ == "__main__":
    main()
