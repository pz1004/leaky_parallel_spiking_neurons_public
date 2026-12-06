"""Locations shared by the scripts.

By default every run, generated configuration, and output stays inside the repository (all are git-ignored),
and datasets are read from ../data as the configurations state. Each location can be moved with the
environment variable named beside it.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def _location(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from experiments.release_paths import EVIDENCE as PIPELINE_EVIDENCE  # noqa: E402  (LPSN_EVIDENCE_ROOT)

# Training runs. The configurations of each study name these folders as their output root.
RUNS = _location("LPSN_RUNS", REPOSITORY / "runs")
MAIN_RUNS = RUNS / "main"                                  # configs/studies.yml
NATIVE = MAIN_RUNS / "temporal_native"
HARDVS_MAIN = MAIN_RUNS / "hardvs_main"
ARCHITECTURE_RUNS = RUNS / "architecture" / "architecture_study"   # configs/architecture
COMPONENT_RUNS = RUNS / "architecture" / "component_study"         # configs/components
STUDY_RUNS = RUNS / "studies"                              # configurations frozen by scripts/studies

# Outputs of the scripts in scripts/studies, scripts/analysis, scripts/equivalence, scripts/execution, scripts/figures.
OUTPUTS = _location("LPSN_OUTPUTS", REPOSITORY / "outputs")
CONFIGS = OUTPUTS / "configs"
EVIDENCE = OUTPUTS / "studies"
MAIN_STUDY_TABLES = EVIDENCE / "main_study"                # scripts/main_study/summarize_main_study.py
FIGURES = OUTPUTS / "figures"

# Inputs written by the main-study pipeline (experiments.expand_matrix and experiments.cli analyze).
MAIN_CONFIGS = _location("LPSN_MAIN_CONFIGS", REPOSITORY / "generated_configs")
AGGREGATES = _location("LPSN_AGGREGATES", REPOSITORY / "aggregates")
MANIFESTS = REPOSITORY / "manifests"
FRAME_CACHE = _location("LPSN_FRAME_CACHE", REPOSITORY / "frame_cache")
PY = Path(os.environ.get("LPSN_PYTHON", sys.executable))

SEEDS = [42, 123, 256, 512, 1024]
DATASETS = ["dvs_gesture", "cifar10_dvs"]          # queue order: DVS-Gesture block first

# Training code whose hashes are frozen with each study protocol and checked before every training and evaluation.
TRAINING_SOURCES = ["experiments/__init__.py", "experiments/cli.py", "experiments/config.py", "experiments/data.py",
                    "experiments/engine.py", "experiments/expand_matrix.py", "experiments/model.py",
                    "experiments/neurons.py", "experiments/release_paths.py", "experiments/statistics.py",
                    "lpsn_neuron.py", "lpsn_variants.py"]


def training_source_hashes() -> dict[str, str]:
    """SHA-256 of every training source, keyed by its path relative to the repository."""
    hashes = {}
    for name in TRAINING_SOURCES:
        digest = hashlib.sha256()
        with (REPOSITORY / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return hashes
