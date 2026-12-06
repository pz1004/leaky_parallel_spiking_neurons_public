"""Freeze a training study before any of its runs start.

Usage: prepare_study.py --study replication|matched_controls|dvs_lip_hardvs30

Writes the study's configs, evidence/protocol_<study>.json and evidence/implementation_freeze_<study>.json,
after checking every config against its source. Refuses to change an existing frozen file. The protocol and the
freeze record the training-source hashes that run_queue.py checks before every training and evaluation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import (COMPONENT_RUNS, CONFIGS, EVIDENCE, FRAME_CACHE, MAIN_CONFIGS, MANIFESTS, NATIVE,  # noqa: E402
                                  PIPELINE_EVIDENCE, REPOSITORY, SEEDS, STUDY_RUNS, TRAINING_SOURCES,
                                  training_source_hashes)
from experiments.config import file_sha256, load_config, stable_hash, utc_now  # noqa: E402
from experiments.data import load_split_manifest  # noqa: E402

DVS_LIP_HARDVS30_SEEDS = [42, 123, 256, 512, 1024, 2048, 4096]
GESTURE_FIRST = ["dvs_gesture", "cifar10_dvs"]
REPLICATION_SEEDS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
ALLOWED_CHANGES = {"seed", "experiment_id", "frame_cache_root", "output_root"}

STUDIES = {
    "replication": dict(
        purpose="independent seven-seed replication of the T=32 VGG-Small comparison of PSN, A1 and A2 on CIFAR10-DVS and DVS-Gesture",
        datasets=GESTURE_FIRST, seeds=REPLICATION_SEEDS,
        conditions={
            "rep_psn": dict(experiment_id="replication_t32", model="psn", model_params={}),
            "rep_a1": dict(experiment_id="replication_t32", model="lpsn_a1_lif_init", model_params={}),
            "rep_a2": dict(experiment_id="replication_t32", model="lpsn_a2_soft", model_params={}),
        },
        order=["rep_psn", "rep_a1", "rep_a2"],
        gates={
            "gate_a1_replay": dict(experiment_id="replication_gate_a1_replay", model="lpsn_a1_lif_init", model_params={},
                                   dataset="dvs_gesture", seed=42,
                                   reference=NATIVE / "dvs_gesture" / "lpsn_a1_lif_init" / "T32" / "seed_42",
                                   description="replay of the main study's DVS-Gesture A1 seed-42 run; must be bit-identical"),
            "gate_a2_replay": dict(experiment_id="replication_gate_a2_replay", model="lpsn_a2_soft", model_params={},
                                   dataset="dvs_gesture", seed=42,
                                   reference=NATIVE / "dvs_gesture" / "lpsn_a2_soft" / "T32" / "seed_42",
                                   description="replay of the main study's DVS-Gesture A2 seed-42 run; must be bit-identical"),
        },
        families={
            "replication_macro_f1": [dict(dataset=d, left=left, right="rep_psn") for d in GESTURE_FIRST
                                     for left in ("rep_a1", "rep_a2")],
        },
        primary_test=("exact one-sided Wilcoxon signed-rank test (alternative: left minus right greater than zero) on the "
                      "seven seed differences in test macro-F1, Holm adjustment over the four contrasts of the family; "
                      "this is the test of the primary comparisons of the five-seed study. With seven nonzero differences the minimum "
                      "attainable p is 1/128, below the first Holm threshold 0.05/4"),
        secondary=["test accuracy, descriptive",
                   "A2 minus A1 in macro-F1 per dataset: exact two-sided signed-rank p, descriptive",
                   "paired t-test, d_z with noncentral-t 95% CI, seed-bootstrap and t-based 95% intervals",
                   "crossed seed x test-example paired bootstrap, 2000 replicates, rng 20240723, percentile 2.5/97.5",
                   "per-seed exact McNemar test on example correctness",
                   "pooled twelve-seed means and intervals combining these seeds with the five study seeds, descriptive only"],
        reporting_rule=("If all four contrasts have Holm-adjusted p < 0.05, the article reports that an independent replication "
                        "with seven seeds, specified before training, confirms both anchored variants above PSN on both "
                        "datasets under the exact test. Any contrast with Holm-adjusted p >= 0.05 is named as not confirmed, "
                        "with its estimate and interval, in the article and the abstract."),
        relation_to_other_runs=("specified after the five-seed results were known; the seven seeds are disjoint from the five "
                                "study seeds (also for s+1 and s+2), so the confirmatory test uses only the replication runs; "
                                "the five-seed prespecified analysis is unchanged"),
        stopping_rule=("train all 42 runs with the unchanged recipe; test-evaluate a dataset only after all 21 of its trainings "
                       "complete; no interim test reads; incomplete runs may only be restarted from scratch"),
        gate_rule="launch only if the A1 and A2 replays reproduce their reference runs' metrics.jsonl and selected weights bit-identically",
    ),
    "matched_controls": dict(
        purpose=("gain-matched diagonal controls for the tau=4 and tau=8 fixed kernels, and PSN with its own Adam learning "
                 "rate for the temporal weight and bias, on VGG-Small at T=32 on CIFAR10-DVS and DVS-Gesture"),
        datasets=GESTURE_FIRST, seeds=SEEDS,
        recipe=("unchanged VGG-Small T=32 recipe (Adam 1e-3, micro-batch 16, effective batch 64, 200-epoch cap, patience 15, "
                "validation macro-F1 selection); diagonal controls start from the configs of the tau=2 diagonal runs and "
                "change only model_params.tau; PSN learning-rate conditions start from the PSN configs of the same seed and "
                "change only optimizer_lr_overrides"),
        conditions={
            "diag_tau4": dict(experiment_id="controls_diagonal_tau4", model="fixed_diagonal", model_params={"tau": 4.0},
                              source="component:fixed_diagonal",
                              allowed_changes=["experiment_id", "frame_cache_root", "output_root", "model_params"],
                              description="fixed diagonal operator with the row sums 1-0.75^t of the tau=4 kernel"),
            "diag_tau8": dict(experiment_id="controls_diagonal_tau8", model="fixed_diagonal", model_params={"tau": 8.0},
                              source="component:fixed_diagonal",
                              allowed_changes=["experiment_id", "frame_cache_root", "output_root", "model_params"],
                              description="fixed diagonal operator with the row sums 1-0.875^t of the tau=8 kernel"),
            "psn_lr1e-4": dict(experiment_id="controls_psn_lr1e-4", model="psn", model_params={},
                               source="temporal_native",
                               overrides={"optimizer_lr_overrides": {"psn_weight": 1e-4, "psn_bias": 1e-4}},
                               allowed_changes=["experiment_id", "frame_cache_root", "output_root", "optimizer_lr_overrides"],
                               description="PSN with Adam learning rate 1e-4 for its temporal weight and bias, 1e-3 elsewhere"),
            "psn_lr1e-2": dict(experiment_id="controls_psn_lr1e-2", model="psn", model_params={},
                               source="temporal_native",
                               overrides={"optimizer_lr_overrides": {"psn_weight": 1e-2, "psn_bias": 1e-2}},
                               allowed_changes=["experiment_id", "frame_cache_root", "output_root", "optimizer_lr_overrides"],
                               description="PSN with Adam learning rate 1e-2 for its temporal weight and bias, 1e-3 elsewhere"),
        },
        order=["diag_tau4", "diag_tau8", "psn_lr1e-4", "psn_lr1e-2"],
        gates={
            "gate_psn_replay": dict(experiment_id="matched_controls_gate_psn_replay", model="psn", model_params={},
                                    source="temporal_native", dataset="dvs_gesture", seed=42,
                                    allowed_changes=["experiment_id", "frame_cache_root", "output_root"],
                                    reference=NATIVE / "dvs_gesture" / "psn" / "T32" / "seed_42",
                                    description="replay of the main study's DVS-Gesture PSN seed-42 run; must be bit-identical"),
            "gate_diagonal_replay": dict(experiment_id="matched_controls_gate_diagonal_replay", model="fixed_diagonal", model_params={},
                                         source="component:fixed_diagonal", dataset="dvs_gesture", seed=42,
                                         allowed_changes=["experiment_id", "frame_cache_root", "output_root"],
                                         reference=COMPONENT_RUNS / "dvs_gesture" / "fixed_diagonal" / "T32" / "seed_42",
                                         description="replay of the component study's DVS-Gesture tau=2 diagonal seed-42 run; must be bit-identical"),
            "gate_psn_equal_rate": dict(experiment_id="matched_controls_gate_psn_equal_rate", model="psn", model_params={},
                                        source="temporal_native", dataset="dvs_gesture", seed=42,
                                        overrides={"optimizer_lr_overrides": {"psn_weight": 1e-3, "psn_bias": 1e-3}},
                                        allowed_changes=["experiment_id", "frame_cache_root", "output_root", "optimizer_lr_overrides"],
                                        reference=NATIVE / "dvs_gesture" / "psn" / "T32" / "seed_42",
                                        description="PSN with separate optimizer groups at the shared rate 1e-3; must reproduce the main study's run bit-identically"),
        },
        reused={
            "psn": "native:psn", "a1": "native:lpsn_a1_lif_init", "diag_tau2": "component:fixed_diagonal",
            "tau4": "study:controls_kernel_tau4/lpsn_a1_lif_init", "tau8": "study:controls_kernel_tau8/lpsn_a1_lif_init",
        },
        families={
            "diagonal_gain_macro_f1": [dict(dataset=d, left=left, right=right) for d in GESTURE_FIRST
                                       for left, right in (("tau4", "diag_tau4"), ("tau8", "diag_tau8"),
                                                           ("diag_tau4", "diag_tau2"), ("diag_tau8", "diag_tau2"))],
            "psn_temporal_lr_macro_f1": [dict(dataset=d, left=left, right=right) for d in GESTURE_FIRST
                                         for left, right in (("psn_lr1e-4", "psn"), ("psn_lr1e-2", "psn"),
                                                             ("a1", "psn_lr1e-4"), ("a1", "psn_lr1e-2"))],
        },
        primary_test="two-sided paired t-test on the five seed differences in test macro-F1 (df=4), Holm adjustment within each family",
        secondary=["exact two-sided signed-rank p (minimum attainable 0.0625 with five seeds)",
                   "d_z with noncentral-t 95% CI; seed-bootstrap and t-based 95% intervals",
                   "crossed seed x test-example paired bootstrap, 2000 replicates, rng 20240723, percentile 2.5/97.5",
                   "per-seed exact McNemar test on example correctness", "test accuracy, descriptive",
                   "online training accuracy at epochs 2, 10 and 20, descriptive"],
        reporting_rule=("Diagonal family: if the gain-matched diagonals stay near A1 (diag_tau4 and diag_tau8 minus diag_tau2 "
                        "not below zero after Holm) while the kernels fall below them (tau4 minus diag_tau4 and tau8 minus "
                        "diag_tau8 below zero after Holm), the article states that longer integration, not the lower early "
                        "gain, lowers macro-F1; if the diagonals fall with the kernels and the kernel-minus-diagonal contrasts "
                        "are not below zero, it states that the loss reflects the lower early gain; otherwise it reports the "
                        "outcome per dataset. Learning-rate family: on a dataset where A1 minus PSN is above zero after Holm at "
                        "both temporal learning rates, the article states that PSN's deficit persists across a 100-fold range "
                        "of temporal learning rates; on a dataset where either contrast is not above zero after Holm, the "
                        "abstract, results and conclusion state that PSN's deficit depends on its temporal learning rate there "
                        "and qualify the main comparison accordingly."),
        relation_to_other_runs=("specified after the horizon, factor and initialization results were known; reuses the "
                                "five-seed PSN, A1, tau=2 diagonal, tau=4 and tau=8 runs, paired by seed"),
        stopping_rule=("train all 40 runs with the unchanged recipe; test-evaluate a dataset only after all 20 of its trainings "
                       "complete; no interim test reads; incomplete runs may only be restarted from scratch"),
        gate_rule=("launch only if the PSN replay, the tau=2 diagonal replay and the equal-rate PSN run reproduce their "
                   "reference metrics.jsonl and selected weights bit-identically"),
    ),
    "dvs_lip_hardvs30": dict(
        purpose=("PSN, A1 and A2 on DVS-Lip (recorded lip-reading, 100 words, T=32) and on HARDVS-30 (HARDVS classes "
                 "0, 10, ..., 290, T=16), VGG-Small, seven seeds each"),
        datasets=["dvs_lip", "hardvs30"], seeds=DVS_LIP_HARDVS30_SEEDS,
        frame_cache_root=FRAME_CACHE,
        manifests={"dvs_lip": MANIFESTS / "dvs_lip.json", "hardvs30": MANIFESTS / "hardvs30.json"},
        dataset_source={"dvs_lip": "template:temporal_native/cifar10_dvs/{model}/T32/seed_42.yml",
                        "hardvs30": "template:hardvs_main/hardvs/{model}/T16/seed_42.yml"},
        dataset_overrides={"dvs_lip": {"dataset": "dvs_lip", "split_manifest": str(MANIFESTS / "dvs_lip.json")},
                           "hardvs30": {"dataset": "hardvs30", "split_manifest": str(MANIFESTS / "hardvs30.json"), "epochs": 200}},
        recipe=("DVS-Lip: the CIFAR10-DVS recipe at T=32 (Adam 1e-3, micro-batch 16, effective batch 64, 200-epoch cap, "
                "patience 15, validation macro-F1 selection). HARDVS-30: the HARDVS recipe at T=16 (micro-batch 8, "
                "effective batch 64, patience 15) with the epoch cap raised from 100 to 200 so that the cap cannot "
                "truncate training. Each config starts from the model's seed-42 config of that recipe and changes only "
                "dataset, split manifest, seed, experiment_id, output location and (HARDVS-30) the epoch cap"),
        conditions={
            "psn": dict(experiment_id="dvs_lip_hardvs30", model="psn", model_params={}),
            "a1": dict(experiment_id="dvs_lip_hardvs30", model="lpsn_a1_lif_init", model_params={}),
            "a2": dict(experiment_id="dvs_lip_hardvs30", model="lpsn_a2_soft", model_params={}),
        },
        order=["psn", "a1", "a2"],
        allowed_changes=["dataset", "split_manifest", "seed", "experiment_id", "frame_cache_root", "output_root", "epochs"],
        gates={
            "gate_psn_replay": dict(experiment_id="dvs_lip_hardvs30_gate_psn_replay", model="psn", model_params={},
                                    source="temporal_native", dataset="dvs_gesture", seed=42,
                                    allowed_changes=["experiment_id", "frame_cache_root", "output_root"],
                                    reference=NATIVE / "dvs_gesture" / "psn" / "T32" / "seed_42",
                                    description="replay of the main study's DVS-Gesture PSN seed-42 run; must be bit-identical"),
        },
        reused={},
        families={
            "dvs_lip_macro_f1": [dict(dataset="dvs_lip", left=left, right="psn") for left in ("a1", "a2")],
            "hardvs30_macro_f1": [dict(dataset="hardvs30", left=left, right="psn") for left in ("a1", "a2")],
        },
        family_tests={
            "dvs_lip_macro_f1": ("exact one-sided Wilcoxon signed-rank test (alternative: anchored minus PSN greater than "
                                 "zero) on the seven seed differences in test macro-F1, Holm adjustment over the two contrasts; "
                                 "the test of the primary comparisons of the five-seed study"),
            "hardvs30_macro_f1": ("exact two-sided Wilcoxon signed-rank test on the seven seed differences in test macro-F1, "
                                  "Holm adjustment over the two contrasts (two-sided because full HARDVS reversed A1's "
                                  "ordering)"),
        },
        primary_test="per family, see family_tests; minimum attainable p with seven seeds: 1/128 one-sided, 2/128 two-sided",
        secondary=["test accuracy, descriptive", "A2 minus A1 macro-F1 per dataset: exact two-sided signed-rank p, descriptive",
                   "paired t-test, d_z with noncentral-t 95% CI, seed-bootstrap and t-based 95% intervals",
                   "crossed seed x test-example paired bootstrap, 2000 replicates, rng 20240723, percentile 2.5/97.5",
                   "per-seed exact McNemar test on example correctness",
                   "online training accuracy, validation accuracy, selected epoch and cap hits, descriptive",
                   "per-recording event count, duration, bin duration and active-bin fraction of the test split, descriptive"],
        reporting_rule=("DVS-Lip: reported as found; if both contrasts have Holm-adjusted p < 0.05, the article reports that "
                        "both anchored variants exceed PSN on DVS-Lip under the exact test, and a contrast with p >= 0.05 is "
                        "reported with its estimate and interval, including any reversal of A1 below PSN. HARDVS-30: if A1's "
                        "mean macro-F1 is at or above PSN's, the article states that the full-HARDVS reversal is associated "
                        "with the full label space and training-set scale, which this subset does not separate; if A1's mean "
                        "is below PSN's, it states that reducing HARDVS to 30 classes does not remove the reversal. Either way "
                        "it states the differences from full HARDVS: 30 versus 300 classes, 6,435 versus 64,516 training "
                        "recordings, and a 200- versus 100-epoch cap."),
        relation_to_other_runs=("DVS-Lip was specified after the other studies were complete; the HARDVS-30 subset was "
                                "specified after the full-HARDVS results were known, with the class rule fixed in the code "
                                "(every tenth class); seeds are the five study seeds plus 2048 and 4096"),
        stopping_rule=("train all 42 runs; test-evaluate a dataset only after all 21 of its trainings complete; no interim "
                       "test reads; incomplete runs may only be restarted from scratch"),
        gate_rule="launch only if the PSN replay reproduces its reference run's metrics.jsonl and selected weights bit-identically",
    ),
}


def write_frozen(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"Refusing to change frozen file: {path}")
        return
    path.write_text(text)


def source_config(kind: str, dataset: str, seed: int, model: str) -> Path:
    """Config a run starts from: a model's seed-42 or same-seed temporal_native config, a component-study run's, or a
    main-study config template (path relative to MAIN_CONFIGS with a {model} placeholder)."""
    if kind.startswith("template:"):
        path = MAIN_CONFIGS / kind.split(":", 1)[1].format(model=model)
    elif kind == "temporal_native_seed42":
        path = MAIN_CONFIGS / f"temporal_native/{dataset}/{model}/T32/seed_42.yml"
    elif kind == "temporal_native":
        path = MAIN_CONFIGS / f"temporal_native/{dataset}/{model}/T32/seed_{seed}.yml"
    elif kind.startswith("component:"):
        path = COMPONENT_RUNS / dataset / kind.split(":", 1)[1] / "T32" / f"seed_{seed}" / "config.yml"
    else:
        raise ValueError(kind)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def reused_run_dir(kind: str, dataset: str, seed: int) -> Path:
    if kind.startswith("native:"):
        return NATIVE / dataset / kind.split(":", 1)[1] / "T32" / f"seed_{seed}"
    if kind.startswith("component:"):
        return COMPONENT_RUNS / dataset / kind.split(":", 1)[1] / "T32" / f"seed_{seed}"
    if kind.startswith("study:"):
        experiment, model = kind.split(":", 1)[1].split("/")
        return STUDY_RUNS / experiment / dataset / model / "T32" / f"seed_{seed}"
    raise ValueError(kind)


def make_config(dataset: str, seed: int, spec: dict, subdir: str) -> dict:
    source = source_config(spec.get("source", "temporal_native_seed42"), dataset, seed, spec["model"])
    base = load_config(source)
    raw = {**asdict(base), "seed": seed, "experiment_id": spec["experiment_id"], "model": spec["model"],
           "model_params": dict(spec["model_params"]),
           "frame_cache_root": str(spec.get("frame_cache_root", FRAME_CACHE)),
           "output_root": str(STUDY_RUNS), **spec.get("overrides", {})}
    raw["condition"] = asdict(base.condition)
    path = CONFIGS / subdir / dataset / f"seed_{seed}.yml"
    write_frozen(path, yaml.safe_dump(raw, sort_keys=True))
    config = load_config(path)
    changed = {k for k, v in asdict(config).items() if asdict(base).get(k) != v}
    allowed = set(spec.get("allowed_changes", ALLOWED_CHANGES))
    if not changed <= allowed:
        raise RuntimeError(f"{path}: unexpected differences from {source}: {sorted(changed - allowed)}")
    manifest = load_split_manifest(Path(config.split_manifest))
    return {"config": str(path), "sha256": file_sha256(path), "config_hash": config.config_hash,
            "run_dir": str(config.run_dir), "dataset": dataset, "seed": seed, "model": config.model,
            "model_params": config.model_params, "experiment_id": config.experiment_id,
            "source_config": str(source), "source_config_sha256": file_sha256(source),
            "fields_changed_from_source": sorted(changed), "split_hash": manifest["split_hash"]}


def implementation_freeze(datasets: list[str], manifests: dict | None = None) -> dict:
    training = training_source_hashes()
    reference = json.loads((PIPELINE_EVIDENCE / "implementation_freeze.json").read_text())["source_files"]
    compared = [p for p in TRAINING_SOURCES if p in reference]
    mismatch = [p for p in compared if training[p] != reference[p]]
    if mismatch:
        raise RuntimeError(f"training sources differ from the architecture-and-component study's freeze: {mismatch}")
    record = {"training_source_sha256": training, "training_sources_equal_reference_freeze": len(compared)}
    import spikingjelly
    import torch
    sj = Path(spikingjelly.__file__).parent / "activation_based"
    sj_files = ["neuron/psn.py", "neuron/lif.py", "neuron/base_node.py", "surrogate.py", "base.py", "functional/__init__.py"]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    a100 = [line.split(", ")[1].strip() for line in gpu.splitlines() if "A100" in line]
    return {
        "frozen_at": utc_now(), **record,
        "spikingjelly_sha256": {f: file_sha256(sj / f) for f in sj_files},
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": sys.version.split()[0], "a100_uuid": a100[0] if a100 else None,
        "split_manifest_sha256": {ds: file_sha256(Path((manifests or {}).get(ds, MANIFESTS / f"{ds}.json"))) for ds in datasets},
        "scripts_sha256": {p.relative_to(REPOSITORY).as_posix(): file_sha256(p)
                           for p in sorted((REPOSITORY / "scripts").rglob("*.py"))},
    }


def clean_per_sample(run_dir: Path) -> Path:
    rows = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()]
    clean = [r for r in rows if r.get("condition") == "clean"]
    if len(clean) != 1:
        raise RuntimeError(f"expected one clean test record in {run_dir}")
    p = Path(clean[0]["per_sample_path"])
    return p if p.is_absolute() else run_dir / p.name


def prepare(name: str) -> None:
    spec = STUDIES[name]
    datasets, seeds = spec["datasets"], spec["seeds"]
    runs = []
    for dataset in datasets:
        for seed in seeds:
            for cond in spec["order"]:
                cspec = dict(spec["conditions"][cond])
                if "dataset_source" in spec:
                    cspec["source"] = spec["dataset_source"][dataset]
                if "dataset_overrides" in spec:
                    cspec["overrides"] = {**spec["dataset_overrides"][dataset], **cspec.get("overrides", {})}
                if "allowed_changes" in spec and "allowed_changes" not in cspec:
                    cspec["allowed_changes"] = spec["allowed_changes"]
                if "frame_cache_root" in spec:
                    cspec["frame_cache_root"] = spec["frame_cache_root"]
                row = make_config(dataset, seed, cspec, f"{name}/{cond}")
                row["condition"] = cond
                runs.append(row)
    n = len(datasets) * len(seeds) * len(spec["order"])
    assert len(runs) == n and len({r["run_dir"] for r in runs}) == n, "run directories must be unique"
    gates = []
    for gname, g in spec["gates"].items():
        g = {**g, **({"frame_cache_root": spec["frame_cache_root"]} if "frame_cache_root" in spec else {})}
        row = make_config(g["dataset"], g["seed"], g, f"{name}/{gname}")
        ref = Path(g["reference"])
        row.update(condition=gname, description=g["description"], reference_run_dir=str(ref),
                   reference_checkpoint_sha256=file_sha256(ref / "checkpoint_best.pt"),
                   reference_metrics_sha256=file_sha256(ref / "metrics.jsonl"))
        gates.append(row)
    reused_kinds = spec.get("reused", {"psn": "native:psn", "a1": "native:lpsn_a1_lif_init", "a2": "native:lpsn_a2_soft"})
    reused = []
    for dataset in datasets:
        for seed in SEEDS:
            for label, kind in reused_kinds.items():
                run_dir = reused_run_dir(kind, dataset, seed)
                per_sample = clean_per_sample(run_dir)
                reused.append({"name": label, "dataset": dataset, "seed": seed, "run_dir": str(run_dir),
                               "checkpoint_sha256": file_sha256(run_dir / "checkpoint_best.pt"),
                               "per_sample": str(per_sample), "per_sample_sha256": file_sha256(per_sample)})
    protocol = {
        "schema_version": 1, "study": name, "created_at": utc_now(), "purpose": spec["purpose"],
        "training_source_sha256": training_source_hashes(), "datasets": datasets, "seeds": seeds,
        "implementation_freeze": f"implementation_freeze_{name}.json", "gate_check": f"gate_check_{name}.json",
        "events": f"queue_events_{name}.jsonl",
        "conditions": spec["conditions"], "condition_order": spec["order"],
        "recipe": spec.get("recipe", (
            "unchanged VGG-Small T=32 recipe of the temporal_native configs (Adam 1e-3, micro-batch 16, effective "
            "batch 64, 200-epoch cap, patience 15, validation macro-F1 selection); only seed, experiment_id and "
            "output locations differ from each model's seed-42 config")),
        "runs": runs, "new_training_runs": len(runs), "gate_runs": gates,
        ("five_seed_runs" if name == "replication" else "reused_runs"): reused,
        "families": spec["families"],
        **({"family_tests": spec["family_tests"]} if "family_tests" in spec else {}),
        **({"split_manifests": {k: str(v) for k, v in spec["manifests"].items()}} if "manifests" in spec else {}),
        "primary_metric": "test macro_f1 of the validation-selected checkpoint",
        "primary_test": spec["primary_test"], "secondary": spec["secondary"],
        "reporting_rule": spec["reporting_rule"], "relation_to_other_runs": spec["relation_to_other_runs"],
        "run_order": f"{datasets[0]} block, then {datasets[1]} block; seed-major within blocks; conditions {', '.join(spec['order'])}",
        "stopping_rule": spec["stopping_rule"], "gate_rule": spec["gate_rule"],
    }
    protocol["protocol_hash"] = stable_hash(protocol)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / f"protocol_{name}.json"
    if path.exists():
        old = json.loads(path.read_text())
        a = {k: v for k, v in old.items() if k not in ("created_at", "protocol_hash")}
        b = json.loads(json.dumps({k: v for k, v in protocol.items() if k not in ("created_at", "protocol_hash")}, default=str))
        if stable_hash(a) != stable_hash(b):
            raise RuntimeError(f"Refusing to change frozen {path.name}")
        print(f"{path.name} unchanged:", old["protocol_hash"])
    else:
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True, default=str))
        print("wrote", path, protocol["protocol_hash"])
    freeze_path = EVIDENCE / protocol["implementation_freeze"]
    if not freeze_path.exists():
        freeze_path.write_text(json.dumps(implementation_freeze(datasets, spec.get("manifests")), indent=2, sort_keys=True))
        print("wrote", freeze_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, choices=sorted(STUDIES))
    prepare(parser.parse_args().study)


if __name__ == "__main__":
    main()
