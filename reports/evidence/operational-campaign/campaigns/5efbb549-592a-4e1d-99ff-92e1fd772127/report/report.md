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

- [E001] `campaigns/5efbb549-592a-4e1d-99ff-92e1fd772127/leakage-profile.json` — Profile and leakage evidence; SHA-256 `f4834193706702f7a2eb97549cc0bb41f18cb5a531bca24af4cccea4a5348202`
- [E002] `workspaces/campaigns/5efbb549-592a-4e1d-99ff-92e1fd772127/baseline-linear/result.json` — Fixed linear baseline result; SHA-256 `0805641a472777f384ba0c381f08811437521fab5e1ca7360c8e1feb332f6ce9`
- [E003] `campaigns/5efbb549-592a-4e1d-99ff-92e1fd772127/comparison.json` — Paired champion comparison; SHA-256 `ce606703074da1407a0713599b4ed588f33e99a79921681c7d6d5041d7e36918`
- [E004] `workspaces/campaigns/5efbb549-592a-4e1d-99ff-92e1fd772127/replay-champion/replay.json` — Exact champion replay result; SHA-256 `6000c3f2ac13fa331fd53639cf3bfc66472e5ce18db8d26546ca965c313decc7`
