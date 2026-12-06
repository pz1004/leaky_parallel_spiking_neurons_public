# Dataset Sources and Prepared Formats

Dataset files are obtained separately under their providers' terms. The default
commands use a `data` directory beside the repository, addressed as `../data`.

## CIFAR10-DVS and DVS-Gesture

Source information is available from the [CIFAR10-DVS dataset authors](https://figshare.com/articles/dataset/CIFAR10-DVS_New/4724671)
and [IBM's DVS-Gesture publication and dataset page](https://research.ibm.com/publications/a-low-power-fully-event-based-gesture-recognition-system).
The [TEBN repository](https://github.com/ChaotengDuan/TEBN) describes its
CIFAR10-DVS preprocessing background. A separate [prepared DVS-Gesture NPY release](https://zenodo.org/records/8060604)
is documented by its maintainers; check its files against the format and sample
identifiers required below before using it.

This repository consumes prepared event arrays. It does not provide a converter
from the original CIFAR10-DVS or DVS-Gesture recordings. Conversion must preserve
event coordinates, polarities, timestamps, sample identifiers, and official
DVS-Gesture train/test membership. `experiments.cli prepare` creates a split
manifest from existing arrays; it does not perform that conversion.

```text
data/
  CIFAR10DVS/events_np/<class>/<original_name>_<index>.npz
  DVSGesture/download/ibmGestureTrain/<subject_condition>/<label>.npy
  DVSGesture/download/ibmGestureTest/<subject_condition>/<label>.npy
  HARDVS/raw/{train,val,test}/action_<id>/*.npz
```

| Dataset | Required event representation | Naming and split rules |
| --- | --- | --- |
| CIFAR10-DVS | NPZ with separate, equally sized arrays named `x`, `y`, `p`, and `t` | Preserve class directories and integer filename suffixes. Suffixes below 100 define the test set in each class. A deterministic, class-stratified 10% validation subset is taken from the remaining training examples. |
| DVS-Gesture | A two-dimensional NPY array with event rows; the first four columns are **`x`, `y`, `p`, `t`**, in that order | Filenames contain integer class labels `0`–`10`. The directory prefix before the first underscore identifies the subject. Preserve the `ibmGestureTrain`/`ibmGestureTest` assignment; 20% of training subjects form the deterministic validation subset. |

Coordinates and polarity are loaded as integers; timestamps are loaded as
floating-point values. Polarity should use `0` and `1`. DVS-Gesture arrays with
`[t, x, y, p]` order are incompatible with this loader. Keep all events and their
original timing so that framing covers each recording's complete duration.
The authoritative loader and split logic are in [experiments/data.py](../experiments/data.py).
Compare prepared sample identifiers and assignments with the committed
[split manifests](../manifests/) before training.

Once the prepared files are available, generate the two split manifests:

```bash
python -m experiments.cli prepare --dataset cifar10_dvs --data-root ../data \
  --output manifests/cifar10_dvs.json
python -m experiments.cli prepare --dataset dvs_gesture --data-root ../data \
  --output manifests/dvs_gesture.json
```

## HARDVS

HARDVS is not bundled and must be acquired under its own terms. Labels and the
official training, validation, and test assignment follow the
[official HARDVS project](https://github.com/Event-AHU/HARDVS). The archive
identities, label inventories, and source hashes are pinned in
[hardvs_compact_archive.json](../manifests/hardvs_compact_archive.json). Two
archives are supported:

| Archive | Identity | Samples |
| --- | --- | --- |
| Pinned chunked mirror (reported results) | Hugging Face dataset `pan7386/HARDVS` at commit `dacc5cd5e49b1188f964dbe2a8ece36a69ce38c8`; combined MD5 `ef1099ca11f647958870ada2ef29e2d9` | 107,633 of the 107,646 assigned samples: 64,516 training, 10,734 validation, and 32,383 test |
| Official archive | `MINIHARDVS_EVENT_files.zip`, 244,899,036,166 bytes, MD5 `9c4cc0d9ba043faa17f6f1a9e9aff982` | all 107,646 assigned samples |

**Pinned mirror, as used for the reported results.** The mirror has the size of
the official archive but is not byte-identical to it. A complete read of its
107,710 NPZ members finds six assigned samples unreadable (three training and
three test), and reconciling the labels with the archive's central directory
finds seven consecutive assigned `action_006` training rows without a member.
These 13 samples are excluded. Because the resulting population differs from
the official 107,646-sample split, the mirror is accepted only with an explicit
option, and the dataset integrity record labels its use as a source deviation:

```bash
python scripts/data/acquire_hardvs.py --output ../data/HARDVS/download --workers 8 \
  --allow-known-corrupt-mirror
python scripts/data/prepare_hardvs.py --download ../data/HARDVS/download \
  --data-root ../data --allow-known-corrupt-mirror
```

With this option, acquisition verifies every downloaded chunk, the combined
archive MD5 and SHA-256, all label digests, the inventory of the six unreadable
members, and all 107,646 assigned label identifiers; preparation quarantines the
six unreadable members and excludes them and the seven missing rows.
[hardvs_source_audit.json](../manifests/hardvs_source_audit.json) records the
archive, member, and label reconciliation of the reported data, the 13
exclusions, the CRC coverage of the extracted payload, and the hashes of the
acquisition and preparation records.

**Official archive.** Put the archive at
`../data/HARDVS/download/MINIHARDVS_EVENT_files.zip` and run the same commands
without the option; every assigned training, validation, and test sample is
kept:

```bash
python scripts/data/acquire_hardvs.py --output ../data/HARDVS/download
python scripts/data/prepare_hardvs.py --download ../data/HARDVS/download \
  --data-root ../data
```

**Integrity checks.** Acquisition performs a complete CRC read and writes a
hash-protected record. Preparation refuses to proceed without the matching
record, validates the label digests and split disjointness, creates only
symlinks in `HARDVS/raw/{train,val,test}`, and removes the source archive after
successful extraction unless `--keep-archive` is given. It refuses a dirty
tracked source tree by default and records the preparation commit and the
script and manifest hashes in the dataset integrity record. The downloader
redistributes no data; users remain responsible for the dataset terms and
should prefer the original provider when its client is available.

Generate the HARDVS split manifest after successful archive preparation:

```bash
python -m experiments.cli prepare --dataset hardvs --data-root ../data \
  --output manifests/hardvs.json
```

The main-study audit (`scripts/main_study/audit_main_study.py`) checks a preparation against the current
script and source-specification hashes; with `--published-source` it also requires the acquisition and
preparation provenance recorded in `manifests/hardvs_source_audit.json`. See the
[audit](reproduction.md#aggregation-and-audit).

## DVS-Lip

The [DVS-Lip project page](https://sites.google.com/view/event-based-lipreading)
provides the dataset under its own terms; it is downloaded manually as
`DVS-Lip.zip` (MD5 `2dcb959255122d4cdeb6094ca282494b`). Extract it so that the
recordings sit at `../data/DVS-Lip/{train,test}/<word>/*.npy`. Each file is a
one-dimensional structured NPY array with fields `t`, `x`, `y`, and `p`. The
official test split (4,975 recordings) is kept, and a class-stratified 10% of
the 14,896 official training recordings forms the validation split; no
recording is excluded. The file names carry no speaker identity, so the
validation split is not speaker-disjoint.

```bash
python -m experiments.cli prepare --dataset dvs_lip --data-root ../data \
  --output manifests/dvs_lip.json
```

The manifest records the archive MD5 and a SHA-256 over the contents of all
19,871 files; compare its `split_hash` with the committed
[dvs_lip.json](../manifests/dvs_lip.json).

## HARDVS-30

HARDVS-30 keeps every tenth HARDVS class (original labels 0, 10, ..., 290,
relabeled 0–29 in that order) with the HARDVS splits and exclusions restricted
to those classes: 6,435 training, 1,069 validation, and 3,230 test recordings.
It uses the HARDVS files and is derived from the HARDVS manifest without
reading any data:

```bash
python -c "from pathlib import Path; from experiments.data import derive_class_subset_manifest; \
derive_class_subset_manifest(Path('manifests/hardvs.json'), Path('manifests/hardvs30.json'))"
```

The derived manifest records the `split_hash` of its HARDVS parent.
