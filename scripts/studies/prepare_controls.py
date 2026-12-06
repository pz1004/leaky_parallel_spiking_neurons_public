"""Freeze the control training study before any run starts.

Writes the 40 study configs (+2 gate configs), evidence/protocol.json and
evidence/implementation_freeze.json. Refuses to change an existing frozen file.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import (COMPONENT_RUNS, CONFIGS, DATASETS, EVIDENCE, FRAME_CACHE, MAIN_CONFIGS,  # noqa: E402
                                  MANIFESTS, NATIVE, PIPELINE_EVIDENCE, REPOSITORY, SEEDS, STUDY_RUNS,
                                  TRAINING_SOURCES, training_source_hashes)
from experiments.config import file_sha256, load_config, stable_hash, utc_now  # noqa: E402
from experiments.data import load_split_manifest  # noqa: E402

CONDITIONS = {
    "tau4": dict(experiment_id="controls_kernel_tau4", model="lpsn_a1_lif_init",
                 model_params={"init_tau": 4.0},
                 description="fixed causal exponential LIF kernel, tau=4 (alpha=1/tau=0.25, lambda=0.75), no reset, bias frozen at -1"),
    "tau8": dict(experiment_id="controls_kernel_tau8", model="lpsn_a1_lif_init",
                 model_params={"init_tau": 8.0},
                 description="fixed causal exponential LIF kernel, tau=8 (alpha=0.125, lambda=0.875), no reset, bias frozen at -1"),
    "psn_frozen_bias": dict(experiment_id="controls_psn_frozen_bias", model="lpsn_fixed_kernel_residual",
                            model_params={"init_alpha": 0.0, "residual_mask": "dense", "residual_l2": 0.0, "psn_init": True},
                            description="dense free T x T matrix with PSN Kaiming-uniform initialization and temporal bias frozen at -1 (LP-SN route: zero kernel, dense residual, no penalty)"),
    "causal_psn": dict(experiment_id="controls_causal_psn", model="masked_psn",
                       model_params={"k": 32, "lambda_init": 1.0},
                       description="SpikingJelly MaskedPSN with k=T and lambda=1: lower-triangular free matrix, PSN initialization, learnable bias initialized at -1"),
}
GATES = {
    "gate_psn_replay": dict(experiment_id="controls_gate_psn_replay", model="psn", model_params={},
                            dataset="dvs_gesture", seed=42,
                            description="replay of the main study's DVS-Gesture PSN seed-42 run; must be bit-identical"),
    "gate_lpsn_dense_learned_bias": dict(experiment_id="controls_gate_lpsn_dense_learned_bias",
                                         model="lpsn_fixed_kernel_residual",
                                         model_params={"init_alpha": 0.0, "residual_mask": "dense", "residual_l2": 0.0,
                                                       "psn_init": True, "learnable_bias": True},
                                         dataset="dvs_gesture", seed=42,
                                         description="positive control: the frozen-bias PSN route with a learnable bias, compared with the PSN replay"),
}
ORDER = ["tau4", "tau8", "psn_frozen_bias", "causal_psn"]


def baseline_dirs(dataset: str, seed: int) -> dict[str, Path]:
    comp = COMPONENT_RUNS / dataset
    return {
        "psn": NATIVE / dataset / "psn" / "T32" / f"seed_{seed}",
        "a1": NATIVE / dataset / "lpsn_a1_lif_init" / "T32" / f"seed_{seed}",
        "a2": NATIVE / dataset / "lpsn_a2_soft" / "T32" / f"seed_{seed}",
        "diagonal": comp / "fixed_diagonal" / "T32" / f"seed_{seed}",
        "uniform": comp / "fixed_causal_uniform" / "T32" / f"seed_{seed}",
        "fixed_kernel_residual": comp / "lpsn_fixed_kernel_residual" / "T32" / f"seed_{seed}",
        "a3": comp / "lpsn_a3_kernel" / "T32" / f"seed_{seed}",
    }


def write_frozen(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"Refusing to change frozen file: {path}")
        return
    path.write_text(text)


def make_config(dataset: str, seed: int, spec: dict, subdir: str) -> dict:
    source = MAIN_CONFIGS / f"temporal_native/{dataset}/psn/T32/seed_{seed}.yml"
    base = load_config(source)
    raw = {**asdict(base), "experiment_id": spec["experiment_id"], "model": spec["model"],
           "model_params": dict(spec["model_params"]), "frame_cache_root": str(FRAME_CACHE),
           "output_root": str(STUDY_RUNS)}
    raw["condition"] = asdict(base.condition)
    path = CONFIGS / subdir / dataset / f"seed_{seed}.yml"
    write_frozen(path, yaml.safe_dump(raw, sort_keys=True))
    config = load_config(path)
    manifest = load_split_manifest(Path(config.split_manifest))
    return {"config": str(path), "sha256": file_sha256(path), "config_hash": config.config_hash,
            "run_dir": str(config.run_dir), "dataset": dataset, "seed": seed, "model": config.model,
            "model_params": config.model_params, "experiment_id": config.experiment_id,
            "source_config": str(source), "source_config_sha256": file_sha256(source),
            "split_hash": manifest["split_hash"]}


def clean_per_sample(run_dir: Path) -> Path:
    rows = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()]
    clean = [r for r in rows if r.get("condition") == "clean"]
    if len(clean) != 1:
        raise RuntimeError(f"expected one clean test record in {run_dir}")
    return Path(clean[0]["per_sample_path"]) if Path(clean[0]["per_sample_path"]).is_absolute() else run_dir / Path(clean[0]["per_sample_path"]).name


def implementation_freeze() -> dict:
    training = training_source_hashes()
    reference = json.loads((PIPELINE_EVIDENCE / "implementation_freeze.json").read_text())["source_files"]
    compared = [p for p in TRAINING_SOURCES if p in reference]
    mismatch = [p for p in compared if training[p] != reference[p]]
    if mismatch:
        raise RuntimeError(f"training sources differ from the architecture-and-component study's freeze: {mismatch}")
    import spikingjelly
    import torch
    sj = Path(spikingjelly.__file__).parent / "activation_based"
    sj_files = ["neuron/psn.py", "neuron/lif.py", "neuron/base_node.py", "surrogate.py", "base.py", "functional/__init__.py"]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    a100 = [line.split(", ")[1].strip() for line in gpu.splitlines() if "A100" in line]
    manifests = {ds: str(MANIFESTS / f"{ds}.json") for ds in DATASETS}
    return {
        "frozen_at": utc_now(), "training_source_sha256": training,
        "training_sources_equal_reference_freeze": len(compared),
        "spikingjelly_sha256": {f: file_sha256(sj / f) for f in sj_files},
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": sys.version.split()[0], "a100_uuid": a100[0] if a100 else None,
        "split_manifest_sha256": {ds: file_sha256(Path(p)) for ds, p in manifests.items()},
        "scripts_sha256": {p.relative_to(REPOSITORY).as_posix(): file_sha256(p)
                           for p in sorted((REPOSITORY / "scripts").rglob("*.py"))},
    }


def main() -> None:
    runs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for name in ORDER:
                row = make_config(dataset, seed, CONDITIONS[name], name)
                row["condition"] = name
                runs.append(row)
    gates = []
    for name, spec in GATES.items():
        row = make_config(spec["dataset"], spec["seed"], spec, name)
        row["condition"] = name
        row["description"] = spec["description"]
        gates.append(row)
    assert len(runs) == 40 and len({r["run_dir"] for r in runs}) == 40
    baselines = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for name, run_dir in baseline_dirs(dataset, seed).items():
                per_sample = clean_per_sample(run_dir)
                baselines.append({"name": name, "dataset": dataset, "seed": seed, "run_dir": str(run_dir),
                                  "checkpoint_sha256": file_sha256(run_dir / "checkpoint_best.pt"),
                                  "per_sample": str(per_sample), "per_sample_sha256": file_sha256(per_sample)})
    families = {
        "horizon_macro_f1": [dict(dataset=d, left=l, right=r) for d in DATASETS
                             for l, r in (("tau4", "a1"), ("tau8", "a1"), ("tau8", "tau4"))],
        "psn_factors_macro_f1": [dict(dataset=d, left=l, right=r) for d in DATASETS
                                 for l, r in (("psn_frozen_bias", "psn"), ("causal_psn", "psn"),
                                              ("a1", "psn_frozen_bias"), ("a1", "causal_psn"))],
    }
    protocol = {
        "schema_version": 1, "created_at": utc_now(),
        "purpose": "integration-horizon sweep and PSN factor isolation",
        "conditions": {k: {**v} for k, v in CONDITIONS.items()},
        "recipe": "unchanged VGG-Small T=32 recipe of the main study and the architecture and component study, from the temporal_native psn configs (Adam 1e-3, micro-batch 16, effective batch 64, 200-epoch cap, patience 15, validation macro-F1 selection with accuracy tie-break); training-source hashes recorded in implementation_freeze.json",
        "runs": runs, "new_training_runs": len(runs), "gate_runs": gates,
        "reused_baselines": baselines,
        "families": families,
        "primary_metric": "test macro_f1 of the validation-selected checkpoint", "accuracy": "descriptive",
        "primary_test": "two-sided paired t-test on the five seed differences (df=4), Holm adjustment within each family",
        "secondary": ["exact two-sided signed-rank p (minimum attainable 0.0625 with five seeds)",
                      "Cohen d_z with noncentral-t 95% CI",
                      "crossed seed x test-example paired bootstrap, 2000 replicates, rng 20240723, percentile 2.5/97.5",
                      "per-seed exact McNemar test on example correctness"],
        "descriptive": "integration-horizon curve: fixed_diagonal (lambda=0), A1 (tau=2), tau4, tau8, fixed_causal_uniform; one-factor ladder PSN, psn_frozen_bias, causal_psn, fixed_kernel_residual, A1",
        "disclosures": ["tau sweep keeps alpha=1/tau: first-step gain 0.5/0.25/0.125 changes together with the horizon; diagonal and uniform controls are row-sum-matched to tau=2 only",
                        "psn_frozen_bias uses the LP-SN route (GEMM plus separate bias add, zero kernel; bias is a buffer, 224 fewer trainable parameters)",
                        "causal_psn upper-triangle weights receive no gradient and remain at initialization",
                        "PSN, psn_frozen_bias and causal_psn draw identical initial temporal weights and data order per seed",
                        "no frozen-bias causal free-matrix cell: the bias x look-ahead interaction is not estimated"],
        "run_order": "dvs_gesture block, then cifar10_dvs block; seed-major within blocks; conditions tau4, tau8, psn_frozen_bias, causal_psn",
        "stopping_rule": "train all 40 runs with the unchanged recipe; test-evaluate a dataset only after its 20 trainings complete; no interim test reads; incomplete runs may only be restarted from scratch (deterministic)",
        "gate_rule": "launch only if the PSN replay reproduces the baseline metrics.jsonl and selected weights bit-identically",
    }
    protocol["protocol_hash"] = stable_hash(protocol)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text())
        a = {k: v for k, v in old.items() if k not in ("created_at", "protocol_hash")}
        b = {k: v for k, v in protocol.items() if k not in ("created_at", "protocol_hash")}
        if stable_hash(a) != stable_hash(b):
            raise RuntimeError("Refusing to change frozen protocol.json")
        print("protocol.json unchanged:", old["protocol_hash"])
    else:
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True, default=str))
        print("wrote", path, protocol["protocol_hash"])
    freeze_path = EVIDENCE / "implementation_freeze.json"
    if not freeze_path.exists():
        freeze_path.write_text(json.dumps(implementation_freeze(), indent=2, sort_keys=True))
        print("wrote", freeze_path)


if __name__ == "__main__":
    main()
