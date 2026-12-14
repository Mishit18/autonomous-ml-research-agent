# Airfoil Self-Noise HGB Model Card

Task: OpenML `361235`

## Data

- The pinned public task contains 1,503 rows, five numeric predictors, no missing cells, and no detected split-overlap finding. [E001]

## Reference

- The isolated linear reference achieved RMSE 4.8696986295 on its first official split. [E002]

## Selection and evaluation

- The bounded HGB study completed four trials and selected trial 3 with mean three-fold RMSE 1.5067049738. [E003]
- Against the paired three-fold linear reference, HGB improved oriented mean RMSE by 3.1808 with bootstrap 95% interval [3.0229, 3.3635] and improvement probability 1.0. [E004]

## Limitations

- This is development evidence, not the final locked 24-task benchmark.
- The isolated linear result uses one official split, while the HGB comparison uses three paired official splits.
- Results apply to the pinned OpenML task version and recorded software environment.
- No causal or real-world deployment claim is made.

## Evidence

- [E001] `task-361235-profile.json` — Pinned task profile and split-overlap findings; SHA-256 `dfde08233440e4bd16d4a17445b0168d480ac4408561a9c6183ab47ddb3982a8`
- [E002] `isolated/task-361235-linear/task-361235-linear-isolated/result.json` — Network-disabled container linear reference result; SHA-256 `23eb687774205f43273c4dcee81165ac8b32ab1648a021da4107d7152ab74977`
- [E003] `studies/airfoil-hgb-study/study.json` — Bounded four-trial three-fold HGB optimization summary; SHA-256 `9bcf9a5d7fbefd1f003f197bfd36d1443c614a099ad7fd20963a9f8c901de2ab`
- [E004] `studies/airfoil-hgb-comparison.json` — Paired bootstrap comparison against the linear reference; SHA-256 `f96ea550c26a99ae8d0322429b4f2f5f20c9ae5ff077b5632666cf77ed1b8702`
