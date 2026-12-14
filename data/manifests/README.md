# Dataset manifests

Generated manifests are committed only after dataset metadata, source URLs, licensing information,
versions, schema fingerprints, and SHA-256 hashes are verified. Selection is performed once using a
committed deterministic diversity procedure before locked benchmark execution.

Candidates are first restricted to at most 10,000,000 row-feature cells. This ceiling is applied
before diversity selection, is independent of model outcomes, and keeps repeated evaluation
feasible on the documented 8 GB development GPU and local CPU environment.

Raw datasets are cached locally under `data/cache/` and are not committed.

