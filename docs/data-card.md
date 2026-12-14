# Data card

## Dataset collection

ExperimentForge uses 24 public OpenML tasks selected before locked evaluation: 12 classification
tasks from OpenML-CC18 and 12 regression tasks from OpenML-CTR23. Each suite contains four
development tasks and eight locked tasks. Together the tasks contain 406,498 rows; individual tasks
range from 500 to 96,320 rows and from 5 to 1,777 input features.

`data/manifests/benchmark-v1.json` is the authority. Manifest schema v2 records the OpenML task and
dataset IDs, dataset version, source URL, target, task type, row/feature counts, license text,
selection ranks, development/locked assignment, and SHA-256 digests for source ARFF, official split
definitions, and cached schema. The selection seed and algorithm are also pinned.

## Acquisition and storage

Acquisition is an explicit network-enabled control-plane step. `experimentforge build-manifest`
downloads public OpenML metadata, data, and official splits; `experimentforge verify-cache`
recomputes all digests. Training workers receive the resulting cache read-only and have no network.
Raw datasets are excluded from Git and are never redistributed by this repository.

## Licenses and privacy

The manifest preserves each upstream license string. Fifteen tasks are marked public, seven use a
CC BY variant, one is GPL-compatible data, and one is restricted to non-commercial scholarly and
teaching use. Users must inspect the manifest and upstream record before using an artifact beyond
this research benchmark.

No private or real-user data is accepted by the release benchmark. The project does not assert that
public tabular fields are free of sensitive or proxy attributes. Dataset-level fairness or privacy
claims require a separate domain review and are outside this benchmark.

## Splits and leakage controls

Official OpenML row-ID splits are used directly. Loaders reject incomplete, overlapping, or empty
partitions. Preprocessing is fitted inside each training fold. Profiling identifies target copies,
identifier-like fields, constants, duplicate vectors, conflicting duplicate labels, and overlap
across official partitions. A finding is evidence for review, not an automatic guarantee that every
semantic leakage mechanism has been found.

## Known limitations

The 24 tasks cover varied public tabular classification and regression, not time series, causal
inference, survival analysis, ranking, multimodal inputs, or production drift. OpenML metadata and
license labels can be incomplete. Benchmark results apply to the pinned versions and protocol only.
