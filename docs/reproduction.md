# Reproducing the Paper

This guide lists the commands that produce the article's results, in the order the stages depend on each other:
dataset splits, the five-seed main study, the architecture and component study, the prespecified control and
seven-seed studies, the analyses, and the tables and figures. See the [README](../README.md) for installation and
[datasets.md](datasets.md) for dataset sources and formats.

Run every command from the repository root. The recorded environment uses Python 3.12.13, PyTorch 2.10.0,
torchvision 0.25.0, CUDA 12.8, cuDNN 9.10.2, and SpikingJelly commit `9b87d38`. Choose the GPU with
`CUDA_VISIBLE_DEVICES` before execution; the schedulers keep that setting. Dataset acquisition, training,
evaluation, and measurements are separate stages. Scheduling and freezing commands preview their selection unless
`--execute` is given; dataset preparation and the `experiments.cli` train, evaluate, and benchmark commands act
immediately.

## Locations

| Location | Contents | Variable |
| --- | --- | --- |
| `generated_configs/` | expanded main-study configurations and the architecture and component study's frozen configurations | `LPSN_MAIN_CONFIGS` |
| `runs/main/`, `runs/architecture/`, `runs/studies/` | training runs of the main study, the architecture and component study, and the prespecified studies | `LPSN_RUNS` |
| `aggregates/` | main-study aggregates written by `experiments.cli analyze` and `aggregate_diagnostics.py` | `LPSN_AGGREGATES` |
| `outputs/evidence/` | protocol, measurements, diagnostics, and summaries of the main and architecture and component studies | `LPSN_EVIDENCE_ROOT` |
| `outputs/configs/`, `outputs/studies/`, `outputs/figures/` | frozen configurations, protocols, analyses, and tables of the prespecified studies and analyses; figures | `LPSN_OUTPUTS` |
| `frame_cache/` | lossless float32 frame caches | `LPSN_FRAME_CACHE` |

All of these are ignored by Git. `LPSN_PYTHON` selects the interpreter for the training and evaluation
subprocesses of the queue (default: the running interpreter).

## Platform and Hardware

The workflow targets Linux and uses POSIX file locks and symlinks. Install Git, Conda, and the system `unzip`
utility in addition to the pinned Python environment. The study configurations use `cuda:0` and require an NVIDIA
GPU with a driver compatible with the CUDA 12.8 PyTorch wheels; the neuron example and the synthetic smoke
configuration run on the CPU.

The reference worker budget targets an NVIDIA A100 80 GB. On a GPU with less memory, reduce `--workers` and
`--temporal-worker-budget` when scheduling runs. Energy measurements require an A100 with the cumulative NVML
energy counter, and the measurement scripts require `nvidia-smi` and `libnvidia-ml.so.1` from the NVIDIA driver.
Timing and energy values depend on the GPU, driver, workload, and background activity; the implementation
benchmarks record the measured device name and UUID.

HARDVS needs space for its approximately 245 GB archive and 257 GB extracted payload during preparation, plus
the frame caches. Figures need `requirements-plotting.txt`.

## Dataset Splits

Prepare event arrays under `../data` as described in [datasets.md](datasets.md), then write the split manifests:

```bash
python -m experiments.cli prepare --dataset cifar10_dvs --data-root ../data --output manifests/cifar10_dvs.json
python -m experiments.cli prepare --dataset dvs_gesture --data-root ../data --output manifests/dvs_gesture.json
python -m experiments.cli prepare --dataset hardvs --data-root ../data --output manifests/hardvs.json
python -m experiments.cli prepare --dataset dvs_lip --data-root ../data --output manifests/dvs_lip.json
```

HARDVS-30 is derived from `manifests/hardvs.json` without reading data ([HARDVS-30](datasets.md#hardvs-30)).
Each manifest holds sample identifiers, labels, split membership, and a content hash; compare its `split_hash`
with the committed manifest. The reported HARDVS results use the pinned mirror with its 13 exclusions
([HARDVS](datasets.md#hardvs)).

## Locked Evaluation Protocol

Training never constructs a test dataset. It selects the checkpoint by validation macro-F1, with validation
accuracy as the prespecified tie-breaker:

```bash
python -m experiments.cli train --config <config.yml>
```

The CLI enables strict PyTorch deterministic algorithms, deterministic cuDNN, and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, and each environment manifest records these settings. If an operation has no
deterministic CUDA implementation, training fails rather than continuing with a warning.

The separately invoked evaluation loads only the selected checkpoint:

```bash
python -m experiments.cli evaluate --config <config.yml>
```

Every `(condition, severity, draw)` is recorded in an append-only ledger, and a second evaluation of a recorded
condition is refused. A persistent reservation is written before the test data are read and survives
interruption, so an interrupted condition is not evaluated again without an explicit check; `--skip-completed`
skips only completed ledger entries. Each test opening has its own manifest with the git state, checkpoint epoch
and SHA-256, selection rule, split hash, and hashes of its per-sample and confusion outputs. Per-layer firing
activity, macro metrics, latency, throughput, and peak allocated CUDA memory are machine-readable.

## Main Study

The main study compares LP-SN with PSN and the other comparators over five seeds (42, 123, 256, 512, 1024) with
VGG-Small: native temporal lengths 8, 16, 32, and 64 on CIFAR10-DVS and DVS-Gesture; HARDVS at T=16 for LIF, PSN,
masked PSN, sliding PSN, RPSU, A1, and A2; and CIFAR10-DVS retraining at matched raw-event density, temporal
sparsity, amplitude-only controls, and mass-renormalized thinning. `configs/studies.yml` declares 410
configurations, which use 335 physical runs and 75 deterministic aliases.

Expand the matrix into an empty `generated_configs/`, preview the schedule, and start it:

```bash
python -m experiments.expand_matrix --spec configs/studies.yml --data-root ../data \
  --manifests-root manifests --output generated_configs
python scripts/main_study/run_study_matrix.py --workers 4
python scripts/main_study/run_study_matrix.py --workers 4 --execute
```

The scheduler validates the generated configurations against `configs/studies.yml` and refuses undeclared or
duplicate files without deleting them. It computes lossless float32 frame caches once per raw-event condition,
runs matched models against the same cache, removes a cache only after its whole group succeeds, and resumes from
completed run ledgers. Severity-1 thinning, renormalized thinning, amplitude scaling, and temporal sparsity are
mathematical identity conditions; those cells, and clean declarations shared by two studies, reuse one
deterministic run with an `equivalence_provenance.json` record and are not counted as independent replications.
Every recording is divided into equal-duration bins over its full duration, and a model is built for each native
`T`; zero padding is not used as a sequence-length experiment.

## Perturbation and Temporal Diagnostics

The sensor-motivated corruption grid covers event dropout, background activity, polarity flips, timestamp jitter,
contiguous packet loss, and hot-pixel bursts at three severities, with ten draws per non-clean condition. A
perturbation is determined by sample, condition, severity, and draw, so every model and seed sees the identical
realization. These are synthetic corruptions, not a calibrated sensor model.

```bash
python -m experiments.cli corrupt --output manifests/corruptions.json
python scripts/main_study/run_diagnostics.py --workers 3 --execute
```

`run_diagnostics.py` evaluates the clean-selected T=32 checkpoints of CIFAR10-DVS and DVS-Gesture on all four
evaluation grids of `configs/evaluation_grids.yml`, computes temporal input gradients, and benchmarks the
HARDVS T=16 models. Single commands are also available:

```bash
python -m experiments.cli evaluate-grid --config <clean-T32-config.yml> --manifest manifests/corruptions.json --skip-completed
python -m experiments.cli temporal-influence --config <config.yml> --output <influence.json>
python -m experiments.cli benchmark --config <config.yml> --warmup 100 --iterations 500 --output <benchmark.json>
```

The benchmark uses a synchronized all-zero tensor already on the device and measures model-forward latency only.
Use `evaluate --condition causal_prefix --severity 0.25` (also `0.50`, `0.75`, `1.00`) for causal-prefix
curves, and `reverse` or `permute` for temporal-order controls.

## Aggregation and Audit

```bash
python -m experiments.cli analyze --runs-root runs/main --output aggregates/results.csv
python scripts/main_study/aggregate_diagnostics.py
python scripts/main_study/audit_main_study.py --require-diagnostics
python scripts/main_study/summarize_main_study.py
```

Aggregation uses a crossed bootstrap that resamples training seeds and shared corruption-draw indices
independently and keeps a sampled draw shared across sampled seeds. The audit checks all 410 declarations, the
sealed evaluation outputs and their hashes, sample and confusion counts, alias provenance, and diagnostic
coverage; with `--published-source` it also requires the HARDVS acquisition and preparation provenance of
`manifests/hardvs_source_audit.json`. `summarize_main_study.py` writes the descriptive tables of the main study
that the Supplementary Material reports (class metrics at T=32, validation convergence, HARDVS class-wise recall
and confusions, paired tests) and the inputs of its native-length, matched-retraining, and input-gradient figures
to `outputs/studies/main_study/`.

The named target `smoke` runs synthetic training and evaluation on the CPU:

```bash
python -m experiments.cli reproduce --matrix configs/reproduction.yml --target smoke --execute
```

Its output is single-use; a second invocation refuses a run whose test ledger exists.

## Architecture and Component Study

Half-width VGG-Small and spiking ResNet-18 with PSN, A1, and A2 (60 runs), and five VGG-Small kernel and residual
variants (50 runs: row-sum-matched diagonal, row-sum-matched causal uniform, A3, fixed kernel with residual, and
learned kernel with residual), on CIFAR10-DVS and DVS-Gesture at T=32 with the five seeds. The VGG-Small PSN, A1,
and A2 runs of the main study are reused. Preparation freezes the configurations and source hashes; it does not
train or open a test set.

```bash
python scripts/architectures/prepare.py
python scripts/architectures/prepare.py --execute
python scripts/architectures/run.py --execute
python scripts/architectures/audit.py
```

The queue trains the 110 runs, evaluates each selected checkpoint once on the clean test split, and runs the
synthetic-input forward benchmark. It keeps partial runs for explicit recovery and verifies the frozen source and
configuration hashes. The protocol and records are written to `outputs/evidence/`.

## Measurements

Run GPU stages one at a time with no concurrent training or other GPU work. The main-study schedulers, the
architecture and component queue, and the measurements below share the lock `outputs/evidence/gpu.lock`; the
queue of the prespecified studies and `measure_window.py` share `outputs/studies/gpu.lock`.

```bash
python scripts/main_study/measure_gpu_energy.py
python scripts/main_study/diagnose_checkpoints.py
python scripts/main_study/diagnose_checkpoints.py --layers
python scripts/execution/benchmark_implementations.py
python scripts/reset/run_reset_intervention.py
```

The energy stage covers 20 model, dataset, and batch-size conditions, and layer diagnostics cover 45 checkpoints.
`diagnose_checkpoints.py` without `--layers` reads saved predictions. Implementation comparisons use matched
weights and three validation batches. The reset intervention switches the reset of the 30 selected T=16
checkpoints on validation examples; it does not retrain. Summaries read only saved records:

```bash
python scripts/architectures/aggregate.py
python scripts/main_study/summarize_layer_diagnostics.py
python scripts/execution/summarize_execution_comparison.py
python scripts/reset/summarize_reset_intervention.py
python scripts/architectures/summarize_optimization.py
```

## Prespecified Studies

These studies use VGG-Small at T=32 (HARDVS-30 at T=16). Each is a frozen protocol in `outputs/studies/` with its
configurations, run list, test families, primary test, reporting rule, and stopping rule, together with the hashes
of the training sources and scripts at freezing; the freezing scripts refuse to change a frozen file. Reference
runs of the main study and of the architecture and component study are reused and paired by seed.

| Condition | Model and parameters | Relation to its reference model |
| --- | --- | --- |
| `tau4`, `tau8` | `lpsn_a1_lif_init`, `init_tau` 4 or 8 | A1 with a longer fixed time constant; the gain `alpha = 1/tau` falls with it |
| `psn_frozen_bias` | `lpsn_fixed_kernel_residual`, zero kernel, dense unpenalized residual, PSN initialization | PSN with its temporal bias frozen at `-V_th` |
| `causal_psn` | `masked_psn`, `k = T`, `lambda = 1` | PSN restricted to a lower-triangular (causal) matrix |
| `psn_kernel_init` | `lpsn_fixed_kernel_residual`, dense unpenalized residual started at zero, learnable bias | PSN's trainable matrix and bias, started from A1's kernel and bias |
| `diag_tau4`, `diag_tau8` | `fixed_diagonal`, `tau` 4 or 8 | Diagonal operator with the row sums `1 - (1 - 1/tau)^t` of the `tau4` or `tau8` kernel (gain-matched) |
| `psn_lr1e-4`, `psn_lr1e-2` | `psn`, `optimizer_lr_overrides` 1e-4 or 1e-2 for `psn_weight` and `psn_bias` | PSN with its own Adam learning rate for the temporal weight and bias; 1e-3 for all other parameters |

| Study | Freezing command | Runs | Seeds |
| --- | --- | --- | --- |
| Integration horizon and PSN factors | `scripts/studies/prepare_controls.py` | `tau4`, `tau8`, `psn_frozen_bias`, `causal_psn` on CIFAR10-DVS and DVS-Gesture (40) | five study seeds |
| Kernel initialization | `scripts/studies/prepare_kernel_init.py` | `psn_kernel_init` (10) | five study seeds |
| Matched controls | `scripts/studies/prepare_study.py --study matched_controls` | `diag_tau4`, `diag_tau8`, `psn_lr1e-4`, `psn_lr1e-2` (40) | five study seeds |
| Confirmatory replication | `scripts/studies/prepare_study.py --study replication` | PSN, A1, A2 on CIFAR10-DVS and DVS-Gesture (42) | 2048, 4096, 8192, 16384, 32768, 65536, 131072 |
| DVS-Lip and HARDVS-30 | `scripts/studies/prepare_study.py --study dvs_lip_hardvs30` | PSN, A1, A2 on DVS-Lip (T=32) and HARDVS-30 (T=16, 200-epoch cap) (42) | five study seeds, 2048, 4096 |

The primary tests are the two-sided paired t-test with Holm adjustment within each family for the five-seed
studies, and the exact signed-rank test with Holm adjustment for the seven-seed studies (one-sided, except
two-sided for HARDVS-30).

Each protocol is run by the same queue, selected with `LPSN_PROTOCOL` (default `outputs/studies/protocol.json`,
the integration-horizon and PSN-factor study):

```bash
python scripts/studies/prepare_controls.py
python scripts/studies/verify_conditions.py
python scripts/studies/run_queue.py --gates
python scripts/studies/run_queue.py --worker 1
python scripts/studies/run_queue.py --evaluate
```

For the other protocols, freeze them with their command above and set, for example,
`LPSN_PROTOCOL=outputs/studies/protocol_replication.json` for the three queue commands.

- **Gate runs.** `--gates` replays reference runs of the main study (and, for the matched controls, the
  architecture and component study's `tau=2` diagonal) and requires bit-identical metrics and selected weights
  before any study run starts; workers refuse to start until the protocol's gate check reports a pass.
- **Order and evaluation.** Workers train the DVS-Gesture block before the CIFAR10-DVS block. `--evaluate`
  evaluates a dataset once, after all of its trainings are complete. Creating `outputs/studies/PAUSE` lets each
  worker finish its current run and stop.
- **Monitoring and integrity.** `status.py` reports progress. `audit_queue.py` (integration horizon, PSN factors,
  kernel initialization) and `audit_studies.py` (the three studies of `prepare_study.py`) check configurations,
  training sources, checkpoints, stopping rules, and test reads. `check_kernel_init_all_seeds.py` confirms that
  each kernel-initialization run starts from A1's initial network. `clear_aborted_test_marker.py` releases a run
  whose evaluation failed before any test example was read, and records the incident.
- **Analysis.** `analyze_controls.py` runs the prespecified tests of the integration-horizon, PSN-factor, and
  kernel-initialization families; `analyze_studies.py --study <study>` runs those of the other three studies.

## Analyses

| Analysis | Command |
| --- | --- |
| Post hoc statistics of the main and architecture and component studies | `python scripts/analysis/analyze_statistics.py` |
| PSN temporal-matrix structure | `python scripts/analysis/analyze_temporal_matrices.py` |
| Kernel-initialized PSN matrices | `python scripts/analysis/analyze_kernel_init_psn.py` |
| Temporal-weight substitution | `python scripts/analysis/weight_substitution.py` |
| HARDVS fitting diagnostics | `python scripts/analysis/analyze_fit_diagnostics.py` |
| Dataset temporal statistics | `python scripts/analysis/dataset_temporal_stats.py` |
| Surrogate-gradient diagnostics | `python scripts/analysis/surrogate_diagnostics.py` |
| Layer diagnostics across architectures | `python scripts/analysis/architecture_layer_diagnostics.py` |
| Steady-state rate transfer (Fig. 2) | `python scripts/analysis/rate_transfer.py` |
| Hard-reset gap of A2 networks (validation split, GPU) | `python scripts/analysis/hard_reset_gap.py` |
| A2 and recurrent LIF: spikes and surrogate gradients | `python scripts/equivalence/verify_a2_lif_equivalence.py` |
| Float64 equivalence over all and single checkpoints | `python scripts/equivalence/equivalence_float64_all.py`, `equivalence_float64_case.py` |
| Agreement of deployed A2 and LIF predictions | `python scripts/equivalence/deployment_agreement.py` |
| Reset switch at T=16 on the test splits (one pass) | `python scripts/reset/reset_switch_test.py` |
| Reset switch across backbones at T=32 | `python scripts/reset/reset_switch_backbones.py --phase validation`, then `--phase test` |
| Kernel launches and FLOPs | `python scripts/execution/profile_counts.py` |
| Latency, throughput, energy, and memory across T | `python scripts/execution/measure_window.py` |

The test-split passes of the reset switch run once each and refuse a second pass. `measure_window.py` runs only
when the queue is paused and no other GPU process is present; its 16 CIFAR10-DVS validation inputs are listed,
with their tensor hashes, in `manifests/measurement_inputs.json`.

## Tables and Figures

```bash
python scripts/figures/make_tables.py
python scripts/figures/make_study_tables.py
python scripts/figures/plot_forest.py
python scripts/figures/plot_execution.py
python scripts/figures/plot_supplement_figures.py
```

`plot_forest.py` draws the forest plot of macro-F1 differences from PSN (Fig. 4), `plot_execution.py` the
execution measurements across T (Fig. 5) with their tables, and `plot_supplement_figures.py` the twelve
figures of the Supplementary Material; Fig. 2 comes from `rate_transfer.py`. The table scripts write LaTeX
table bodies and JSON values to `outputs/studies/`.

## Comparators

PSN, masked PSN, and sliding PSN use the pinned SpikingJelly implementations. RPSU is an independent
implementation of the published equations; the authors' code is `Brain-Cog-Lab/PSU` at commit
`89fd724365cd4970cf3cf3802122c9fc22285a71`. All comparators share the VGG-Small backbone and
the optimization recipe of the main study; architecture changes are explicit in the configuration and
run-folder names.

## Scope

The repository contains the source code, portable configurations, split and corruption manifests, and
verification code. Licensed datasets, trained checkpoints, raw measurements, and generated outputs are not
included; reproducing numerical results requires acquiring the data and running the stages above.
