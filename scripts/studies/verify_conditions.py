"""CPU checks of the four control conditions before any training (writes evidence/verify_conditions.json).

1. Structure of each neuron (kernel values, trainability, masks, bias).
2. float64 equivalence: LP-SN dense route with learnable bias vs SpikingJelly PSN;
   SpikingJelly MaskedPSN(k=T, lambda=1) vs the LP-SN causal route.
3. Per-seed identity of initial weights within families, replicating the exact
   command_train sequence (seed_everything -> datasets/loaders -> model).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE, MAIN_CONFIGS, SEEDS  # noqa: E402

import torch  # noqa: E402
from spikingjelly.activation_based import functional, neuron  # noqa: E402

from experiments.config import ExperimentConfig, load_config, utc_now  # noqa: E402
from experiments.data import build_dataset  # noqa: E402
from experiments.engine import make_loader, seed_everything  # noqa: E402
from experiments.model import build_model  # noqa: E402
from experiments.neurons import build_neuron  # noqa: E402
from lpsn_neuron import LPSpikingNeuron  # noqa: E402
from lpsn_variants import build_lpsn_neuron  # noqa: E402
from scripts.studies.prepare_controls import CONDITIONS  # noqa: E402

T = 32
NEURON_LAYERS = [2, 6, 10, 14, 18, 23, 26]


def check(flag: bool, message: str, failures: list[str]) -> None:
    if not flag:
        failures.append(message)


def structure(failures: list[str]) -> dict:
    out = {}
    t = torch.arange(T, dtype=torch.float64)
    d = t[:, None] - t[None, :]
    for name in ("tau4", "tau8"):
        spec = CONDITIONS[name]
        node = build_neuron(spec["model"], T, spec["model_params"])
        tau = spec["model_params"]["init_tau"]
        lam, alpha = 1 - 1 / tau, 1 / tau
        K = node.kernel_weight().double()
        ref = alpha * lam ** d.clamp(min=0) * (d >= 0)
        trainable = [n for n, p in node.named_parameters() if p.requires_grad]
        check(torch.allclose(K, ref, atol=1e-6, rtol=1e-6), f"{name}: kernel mismatch", failures)
        check(not trainable, f"{name}: unexpected trainable params {trainable}", failures)
        check(bool(torch.all(node.bias == -1.0)), f"{name}: bias not -1", failures)
        check(node.soft_reset_strategy == "none", f"{name}: reset enabled", failures)
        out[name] = {"alpha": alpha, "lambda": lam, "first_step_gain": float(K[0, 0]), "row_sum_T": float(K[-1].sum()),
                     "trainable": trainable}
    spec = CONDITIONS["psn_frozen_bias"]
    node = build_neuron(spec["model"], T, spec["model_params"])
    trainable = sorted(n for n, p in node.named_parameters() if p.requires_grad)
    check(trainable == ["delta_W"], f"psn_frozen_bias: trainable {trainable}", failures)
    check(float(node.kernel_weight().abs().max()) == 0.0, "psn_frozen_bias: nonzero kernel", failures)
    check(bool(torch.all(node.residual_mask_tensor == 1)), "psn_frozen_bias: residual not dense", failures)
    check(bool(torch.all(node.bias == -1.0)) and not isinstance(node.bias, torch.nn.Parameter), "psn_frozen_bias: bias not frozen -1", failures)
    check(node.residual_l2 == 0.0, "psn_frozen_bias: residual penalty", failures)
    bound = 1 / math.sqrt(T)
    check(float(node.delta_W.abs().max()) <= bound + 1e-7, "psn_frozen_bias: init outside Kaiming bound", failures)
    out["psn_frozen_bias"] = {"trainable": trainable, "init_max_abs": float(node.delta_W.abs().max()), "kaiming_bound": bound}
    spec = CONDITIONS["causal_psn"]
    node = build_neuron(spec["model"], T, spec["model_params"])
    w = node.masked_weight()
    check(int((torch.triu(w, 1) != 0).sum()) == 0, "causal_psn: upper triangle nonzero", failures)
    check(isinstance(node.bias, torch.nn.Parameter) and bool(torch.all(node.bias == -1.0)), "causal_psn: bias not learnable -1", failures)
    out["causal_psn"] = {"upper_triangle_nonzero": int((torch.triu(w, 1) != 0).sum()),
                         "trainable": sorted(n for n, p in node.named_parameters() if p.requires_grad)}
    return out


def equivalence(failures: list[str]) -> dict:
    torch.manual_seed(0)
    out = {}
    x = torch.randn(T, 4, 6, 5, 5, dtype=torch.float64) * 1.5
    # (a) LP-SN dense route with learnable bias == SpikingJelly PSN
    psn = neuron.PSN(T=T).double()
    lp = build_neuron("lpsn_fixed_kernel_residual", T, {**CONDITIONS["psn_frozen_bias"]["model_params"], "learnable_bias": True}).double()
    lp.load_psn_parameters(psn.weight.detach().clone(), psn.bias.detach().clone())
    for module, key in ((psn, "psn"), (lp, "lp")):
        pass
    xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    sa, sb = psn(xa), lp(xb)
    g = torch.randn_like(sa)
    (sa * g).sum().backward(); (sb * g).sum().backward()
    out["dense_learned_bias_vs_psn"] = {
        "spike_mismatches": int((sa != sb).sum()),
        "input_grad_max_abs": float((xa.grad - xb.grad).abs().max()),
        "weight_grad_max_abs": float((psn.weight.grad - lp.delta_W.grad).abs().max()),
        "bias_grad_max_abs": float((psn.bias.grad - lp.bias.grad).abs().max()),
    }
    r = out["dense_learned_bias_vs_psn"]
    check(r["spike_mismatches"] == 0 and r["input_grad_max_abs"] < 1e-10 and r["weight_grad_max_abs"] < 1e-10 and r["bias_grad_max_abs"] < 1e-10,
          f"dense LP-SN route != PSN: {r}", failures)
    # (b) MaskedPSN(k=T, lambda=1) == LP-SN causal route with learnable bias
    masked = build_neuron("masked_psn", T, CONDITIONS["causal_psn"]["model_params"]).double()
    functional.set_step_mode(masked, "m")
    lc = build_lpsn_neuron(T=T, variant="lpsn_a4a_frozen_bias", learnable_kernel=False, init_alpha=0.0,
                           residual_mask="causal", residual_l2=0.0, psn_init=True, learnable_bias=True).double()
    lc.load_psn_parameters(masked.weight.detach().clone(), masked.bias.detach().clone())
    xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    sa, sb = masked(xa), lc(xb)
    (sa * g).sum().backward(); (sb * g).sum().backward()
    tril = torch.tril(torch.ones(T, T, dtype=torch.float64))
    out["masked_psn_vs_lpsn_causal"] = {
        "spike_mismatches": int((sa != sb).sum()),
        "input_grad_max_abs": float((xa.grad - xb.grad).abs().max()),
        "weight_grad_max_abs_lower": float(((masked.weight.grad - lc.delta_W.grad) * tril).abs().max()),
        "masked_weight_upper_grad_max_abs": float((masked.weight.grad * (1 - tril)).abs().max()),
    }
    r = out["masked_psn_vs_lpsn_causal"]
    check(r["spike_mismatches"] == 0 and r["input_grad_max_abs"] < 1e-10 and r["weight_grad_max_abs_lower"] < 1e-10
          and r["masked_weight_upper_grad_max_abs"] == 0.0, f"MaskedPSN != LP-SN causal route: {r}", failures)
    return out


def initial_state(dataset: str, seed: int, model: str, params: dict) -> dict[str, torch.Tensor]:
    """Replicates command_train up to model construction (CPU)."""
    source = MAIN_CONFIGS / f"temporal_native/{dataset}/psn/T32/seed_{seed}.yml"
    base = load_config(source)
    config = ExperimentConfig.from_mapping({**asdict(base), "model": model, "model_params": dict(params),
                                            "device": "cpu", "num_workers": 0, "condition": asdict(base.condition)})
    seed_everything(config.seed)
    train_dataset, _ = build_dataset(config, "train")
    validation_dataset, _ = build_dataset(config, "val")
    make_loader(train_dataset, config, shuffle=True)
    make_loader(validation_dataset, config, shuffle=False)
    net = build_model(architecture=config.architecture, neuron_name=config.model, time_steps=config.time_steps,
                      num_classes={"cifar10_dvs": 10, "dvs_gesture": 11}[dataset], image_size=config.image_size,
                      neuron_params=config.model_params)
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def temporal_matrix(state: dict, layer: int) -> torch.Tensor:
    for suffix in ("weight", "delta_W"):
        key = f"network.{layer}.{suffix}"
        if key in state and tuple(state[key].shape) == (T, T):
            return state[key]
    raise KeyError(layer)


def spatial(state: dict) -> dict:
    return {k: v for k, v in state.items() if not any(k.startswith(f"network.{l}.") for l in NEURON_LAYERS)}


def init_identity(failures: list[str]) -> dict:
    out = {}
    for dataset in ("dvs_gesture", "cifar10_dvs"):
        for seed in SEEDS:
            psn = initial_state(dataset, seed, "psn", {})
            frozen = initial_state(dataset, seed, CONDITIONS["psn_frozen_bias"]["model"], CONDITIONS["psn_frozen_bias"]["model_params"])
            causal = initial_state(dataset, seed, CONDITIONS["causal_psn"]["model"], CONDITIONS["causal_psn"]["model_params"])
            a1 = initial_state(dataset, seed, "lpsn_a1_lif_init", {})
            tau4 = initial_state(dataset, seed, CONDITIONS["tau4"]["model"], CONDITIONS["tau4"]["model_params"])
            diag = initial_state(dataset, seed, "fixed_diagonal", {})
            row = {
                "psn_family_temporal_identical": all(torch.equal(temporal_matrix(psn, l), temporal_matrix(frozen, l))
                                                     and torch.equal(temporal_matrix(psn, l), temporal_matrix(causal, l)) for l in NEURON_LAYERS),
                "psn_family_spatial_identical": all(torch.equal(v, spatial(frozen)[k]) and torch.equal(v, spatial(causal)[k])
                                                    for k, v in spatial(psn).items()),
                "anchored_family_spatial_identical": all(torch.equal(v, spatial(tau4)[k]) and torch.equal(v, spatial(diag)[k])
                                                         for k, v in spatial(a1).items()),
            }
            out[f"{dataset}/seed_{seed}"] = row
            for key, value in row.items():
                check(value, f"{dataset} seed {seed}: {key} failed", failures)
    return out


def main() -> None:
    failures: list[str] = []
    result = {"created_at": utc_now(), "structure": structure(failures), "equivalence": equivalence(failures),
              "initial_weights": init_identity(failures)}
    result["failures"] = failures
    result["passed"] = not failures
    path = EVIDENCE / "verify_conditions.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps({"passed": result["passed"], "failures": failures, "equivalence": result["equivalence"]}, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
