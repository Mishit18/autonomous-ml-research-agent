# Dataset manifests

Generated manifests are committed only after dataset metadata, source URLs, licensing information,
versions, schema fingerprints, and SHA-256 hashes are verified. Selection is performed once using a
committed deterministic diversity procedure before locked benchmark execution.

Candidates are first restricted to at most 10,000,000 row-feature cells. This ceiling is applied
before diversity selection, is independent of model outcomes, and keeps repeated evaluation
feasible on the documented 8 GB development GPU and local CPU environment.

Raw datasets are cached locally under `data/cache/` and are not committed.

Manifest schema v2 fixes task-level benchmark partitions before model evaluation. Within each
suite, deterministic diversity-selection ranks 1–4 are development tasks and ranks 5–12 are locked
tasks. This produces 4 development and 8 locked tasks for both CC18 and CTR23. Validation rejects
missing or duplicate suite ranks, partition imbalance, or a partition that disagrees with this
rank rule. Official OpenML train/test folds remain pinned independently by `split_url` and
`split_sha256` for every task.

