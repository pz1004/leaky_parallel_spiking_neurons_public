"""Per-group PSN learning rates, the time constant of the fixed controls, and configuration hashes.

The tests build small CPU models; they do not train on or open an experimental dataset.
"""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from spikingjelly.activation_based import functional, neuron

from experiments.cli import _parameter_groups
from experiments.config import ExperimentConfig, config_mapping_hash
from experiments.model import build_model
from experiments.neurons import build_neuron


def configuration(root: Path, **changes) -> ExperimentConfig:
    raw = {
        "schema_version": 1, "experiment_id": "fixture", "dataset": "synthetic", "model": "psn", "seed": 42,
        "time_steps": 8, "data_root": str(root), "split_manifest": str(root / "unused_split.json"),
        "output_root": str(root / "runs"), "device": "cpu",
    }
    raw.update(changes)
    return ExperimentConfig.from_mapping(raw)


def psn_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model("vgg_small", neuron_name="psn", time_steps=8, num_classes=3, image_size=32)


class TrainingControlTests(unittest.TestCase):
    def test_empty_overrides_keep_configuration_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            config = configuration(Path(directory))
            without_field = {key: value for key, value in asdict(config).items() if key != "optimizer_lr_overrides"}
            self.assertEqual(config_mapping_hash(without_field), config.config_hash)
            self.assertEqual(config_mapping_hash(asdict(config)), config.config_hash)
            changed = configuration(Path(directory), optimizer_lr_overrides={"psn_weight": 1e-4, "psn_bias": 1e-4})
            self.assertNotEqual(changed.config_hash, config.config_hash)
            self.assertEqual(config_mapping_hash(asdict(changed)), changed.config_hash)

    def test_unknown_or_nonpositive_overrides_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for overrides in ({"conv_weight": 1e-4}, {"psn_weight": 0.0}):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    configuration(Path(directory), optimizer_lr_overrides=overrides)

    def test_parameter_groups_cover_every_parameter_once(self):
        with tempfile.TemporaryDirectory() as directory:
            model = psn_model()
            plain = _parameter_groups(model, configuration(Path(directory)))
            self.assertEqual([id(p) for p in plain], [id(p) for p in model.parameters()])
            overrides = {"psn_weight": 1e-4, "psn_bias": 1e-2}
            groups = _parameter_groups(model, configuration(Path(directory), optimizer_lr_overrides=overrides))
            ids = [id(p) for group in groups for p in group["params"]]
            self.assertEqual(sorted(ids), sorted(id(p) for p in model.parameters()))
            self.assertEqual(len(ids), len(set(ids)))
            layers = [module for module in model.modules() if type(module) is neuron.PSN]
            self.assertEqual(len(layers), 7)
            by_rate = {group["lr"]: {id(p) for p in group["params"]} for group in groups[1:]}
            self.assertEqual(by_rate[1e-4], {id(layer.weight) for layer in layers})
            self.assertEqual(by_rate[1e-2], {id(layer.bias) for layer in layers})

    def test_equal_rate_groups_update_like_one_group(self):
        def train(overrides: dict[str, float]) -> dict[str, torch.Tensor]:
            with tempfile.TemporaryDirectory() as directory:
                config = configuration(Path(directory), optimizer_lr_overrides=overrides)
                model = psn_model()
                optimizer = torch.optim.Adam(_parameter_groups(model, config), lr=config.learning_rate,
                                             weight_decay=config.weight_decay)
                generator = torch.Generator().manual_seed(1)
                for _ in range(2):
                    functional.reset_net(model)
                    x = torch.rand(2, 8, 2, 32, 32, generator=generator)
                    loss = model(x).float().pow(2).mean() + sum(p.pow(2).sum() for p in model.parameters()) * 1e-6
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                return {name: value.detach().clone() for name, value in model.state_dict().items()}

        one = train({})
        rate = configuration(Path(".")).learning_rate
        two = train({"psn_weight": rate, "psn_bias": rate})
        for name, value in one.items():
            self.assertTrue(torch.equal(value, two[name]), name)

    def test_fixed_controls_take_the_row_sums_of_the_kernel_with_tau(self):
        t = torch.arange(1, 9, dtype=torch.float32)
        default = build_neuron("fixed_diagonal", 8)
        self.assertTrue(torch.equal(default.weight, torch.diag(1.0 - 0.5 ** t)))
        self.assertTrue(torch.equal(build_neuron("fixed_diagonal", 8, {"tau": 2.0}).weight, default.weight))
        for tau in (4.0, 8.0):
            lam = 1.0 - 1.0 / tau
            diagonal = build_neuron("fixed_diagonal", 8, {"tau": tau}).weight.double()
            kernel = torch.tensor([[(1.0 / tau) * lam ** (i - j) if j <= i else 0.0 for j in range(8)] for i in range(8)],
                                  dtype=torch.float64)
            self.assertTrue(torch.allclose(diagonal.sum(1), kernel.sum(1), rtol=0, atol=1e-6))
            self.assertTrue(torch.equal(diagonal, torch.diag(torch.diagonal(diagonal))))
            uniform = build_neuron("fixed_causal_uniform", 8, {"tau": tau}).weight.double()
            self.assertTrue(torch.allclose(uniform.sum(1), kernel.sum(1), rtol=0, atol=1e-6))
        for params in ({"tau": 1.0}, {"alpha": 0.5}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                build_neuron("fixed_diagonal", 8, params)


if __name__ == "__main__":
    unittest.main()
