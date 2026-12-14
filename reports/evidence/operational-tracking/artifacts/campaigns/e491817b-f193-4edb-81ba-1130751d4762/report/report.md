# ExperimentForge research report: task 361235

Task: OpenML `361235`

## Selection

- The fixed baseline and bounded candidates were evaluated on the same official folds; extra_trees was selected. [E002] [E003]

## Reproducibility

- Champion replay agreement was True with maximum absolute score delta 0.0. [E004]

## Data review

- Structural leakage findings and dataset profile remain attached for review. [E001]

## Limitations

- Results cover the pinned task and evaluated official folds only.
- Champion selection is not production deployment approval.

## Evidence

- [E001] `campaigns/e491817b-f193-4edb-81ba-1130751d4762/leakage-profile.json` — Profile and leakage evidence; SHA-256 `f4834193706702f7a2eb97549cc0bb41f18cb5a531bca24af4cccea4a5348202`
- [E002] `workspaces/campaigns/e491817b-f193-4edb-81ba-1130751d4762/baseline-linear/result.json` — Fixed linear baseline result; SHA-256 `447342083b5012e64651879110160b0affe580b11030f831fc337a658924da23`
- [E003] `campaigns/e491817b-f193-4edb-81ba-1130751d4762/comparison.json` — Paired champion comparison; SHA-256 `3f10023bfa79ed66f3dc97ddf86d9557307a911be7162ebc6b90dc466dce7a77`
- [E004] `workspaces/campaigns/e491817b-f193-4edb-81ba-1130751d4762/replay-champion/replay.json` — Exact champion replay result; SHA-256 `176af37eab97049a31c0db0a79f88e1ec99456b8f4361b3362ea9ea7a42f1a2f`
