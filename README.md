# Leaky-Parallel Spiking Neurons With LIF-Anchored Temporal Mixing

This repository contains the code of the article *Leaky-Parallel Spiking Neurons With LIF-Anchored Temporal
Mixing* by Sooyoung Jang, Sungpil Woo, and Ahyun Lee: the LP-SN neuron, the training and evaluation pipeline,
the configurations of every study, and the scripts that compute the reported statistics, tables, and figures.

## Overview

The Leaky-Parallel Spiking Neuron (LP-SN) restricts the learnable temporal mixing of Parallel Spiking Neurons
(PSN) to a causal exponential Toeplitz kernel with an optional residual. Its fixed no-reset variant, A1, keeps a
kernel derived from leaky integrate-and-fire (LIF) dynamics. Its soft-reset variant, A2, builds the exact spike
history sequentially; with matched fixed parameters it reproduces the spikes and surrogate input gradients of a
recurrent LIF neuron with a detached soft reset.

| Variant | Temporal computation | `build_lpsn_neuron` arguments | Trained in the article |
| --- | --- | --- | --- |
| A1 | Fixed exponential kernel, without reset | `variant="a1"` | yes |
| A2 | Fixed exponential kernel with exact soft reset; the reset spike history is detached from gradients | `variant="a2"` | yes |
| A3 | Learnable exponential kernel | `variant="a3"` | yes |
| K+R | Fixed kernel plus a learned, penalized causal residual | `variant="a4a", learnable_kernel=False` | yes |
| K<sub>learned</sub>+R | Learnable kernel plus a learned, penalized causal residual | `variant="a4a"` | yes |
| A4 | Learnable kernel, causal residual, and temporal bias | `variant="a4"` | no |
| A5 | Zero kernel, dense residual with PSN initialization, and learnable temporal bias (PSN recovery) | `variant="a5"` | no |

The trained variants keep the temporal bias frozen at −V<sub>th</sub>. A4 and A5 define mathematical cases of the
family; the article states their properties but does not train them.

## Installation

The reference environment is Linux with Python 3.12, PyTorch 2.10.0 with CUDA 12.8 wheels, and SpikingJelly at
commit `9b87d38`; versions are pinned in [environment.yml](environment.yml).

```bash
git clone https://github.com/pz1004/leaky_parallel_spiking_neurons_public.git
cd leaky_parallel_spiking_neurons_public
conda env create -f environment.yml
conda activate lpsn
```

Figures additionally need `python -m pip install -r requirements-plotting.txt`.

## Usage

Run the example from the repository directory. No dataset or checkpoint is needed, and it runs on the CPU.

```python
import torch
from lpsn_variants import build_lpsn_neuron

T, batch, features = 16, 2, 64
neuron = build_lpsn_neuron(T=T, variant="a1")
x = torch.randn(T, batch, features, requires_grad=True)

spikes = neuron(x)
spikes.mean().backward()  # Surrogate gradients flow to x and upstream layers.
print(spikes.shape)      # torch.Size([16, 2, 64])
```

Inputs use `[time, batch, ...]` order and outputs have the same shape. The time dimension must match `T` at
construction, and only multi-step mode is supported. Each call processes an independent sequence; membrane and
reset state are not carried between calls. A1 and A2 have no trainable neuron parameters but pass gradients to
upstream layers, and A2 constructs its reset history sequentially. For residual variants, add
`neuron.regularization_loss()` to the task loss. See [lpsn_variants.py](lpsn_variants.py) for all options.

## Results

Test accuracy and macro-F1 (%), means over seeds. The article reports the intervals, per-seed values, and tests.

| Dataset | T | Seeds | Metric | PSN | A1 | A2 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| CIFAR10-DVS | 32 | 5 | accuracy / macro-F1 | 65.38 / 65.45 | 71.84 / 71.83 | 71.66 / 71.78 |
| DVS-Gesture | 32 | 5 | accuracy / macro-F1 | 62.73 / 56.63 | 73.11 / 69.07 | 74.92 / 73.21 |
| HARDVS | 16 | 5 | accuracy / macro-F1 | 11.97 / 14.18 | 9.90 / 12.02 | 15.98 / 17.66 |
| CIFAR10-DVS, confirmatory replication | 32 | 7 | macro-F1 | 66.86 | 70.87 | 71.21 |
| DVS-Gesture, confirmatory replication | 32 | 7 | macro-F1 | 55.46 | 65.46 | 73.90 |
| DVS-Lip | 32 | 7 | macro-F1 | 9.44 | 17.48 | 21.63 |
| HARDVS-30 | 16 | 7 | macro-F1 | 52.50 | 45.33 | 45.36 |

All models use VGG-Small. In brief:

- With five seeds, both variants exceed PSN in mean accuracy and macro-F1 on CIFAR10-DVS and DVS-Gesture with
  three backbones and, for VGG-Small, at 8, 16, 32, and 64 timesteps. A confirmatory replication with seven seeds
  disjoint from those of the five-seed study supports the macro-F1 ordering at 32 timesteps (margins 4.01–18.44
  points; Holm-adjusted exact one-sided p = 0.031 for all four contrasts).
- On DVS-Lip, both variants exceed PSN in macro-F1 in every seed (Holm-adjusted p = 0.016) at low absolute
  accuracy. On HARDVS, A1 falls below PSN whereas A2 stays above it; on HARDVS-30, the subset of every tenth
  HARDVS class, both fall below PSN in macro-F1 at similar accuracy (two-sided Holm-adjusted p = 0.031).
- In the controls, a row-sum-matched diagonal operator without cross-time integration slightly exceeds A1 in
  mean macro-F1; longer fixed timescales lower macro-F1, on CIFAR10-DVS mainly through longer integration rather
  than lower gain; learned residuals bring no consistent benefit; and changing PSN's bias, look-ahead,
  initialization, or temporal learning rate individually leaves it below A1.
- With the PyTorch implementations on an NVIDIA A100, A2 computes gradients faster but runs inference more slowly
  than matched recurrent LIF and uses about twice PSN's gross GPU energy per sample at batch 16; A1 matches PSN
  once its matrix is cached.

## Repository layout

```
lpsn_neuron.py, lpsn_variants.py   LP-SN neuron and the named variants A1-A5
experiments/                       datasets, models, training, locked-test evaluation, corruptions, statistics (CLI)
configs/                           main-study matrix (studies.yml), evaluation grids, smoke test,
  architecture/, components/       templates of the architecture and component study
manifests/                         split manifests, corruption grid, HARDVS source records, measurement inputs
scripts/
  data/                            HARDVS acquisition and preparation
  main_study/                      five-seed main study: scheduling, diagnostics, aggregation, audit, tables
  architectures/                   architecture and component study
  studies/                         prespecified control studies, confirmatory replication, DVS-Lip and HARDVS-30
  analysis/                        post hoc statistics and operator, rate, gradient, and hard-reset analyses
  equivalence/                     A2 versus recurrent LIF equivalence checks
  reset/                           reset intervention and reset switch
  execution/                       implementation benchmarks, execution and energy measurements
  figures/                         tables and figures
  common/                          shared locations and statistics
docs/                              reproduction guide and dataset preparation
tests/                             unit and protocol tests
```

## Reproducing the paper

Licensed datasets, trained checkpoints, and raw logs are not distributed; reproducing the reported values requires
acquiring the datasets and retraining. [docs/datasets.md](docs/datasets.md) describes the datasets and their
splits, and [docs/reproduction.md](docs/reproduction.md) gives every command in order, from split preparation to
the tables and figures, together with the hardware the measurements need. Runs, generated configurations, frame
caches, and outputs are written inside the repository (`runs/`, `generated_configs/`, `frame_cache/`,
`aggregates/`, `outputs/`) and are ignored by Git.

The synthetic smoke test runs on the CPU without any dataset:

```bash
python -m experiments.cli reproduce --matrix configs/reproduction.yml --target smoke --execute
python -m unittest discover -s tests -t .
```

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
