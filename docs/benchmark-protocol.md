# Multi-task benchmark protocol

## Objective

The benchmark protocol measures whether bounded autonomous experimentation improves over a
fixed no-search linear baseline across heterogeneous classification and regression tasks. Task
partitions are fixed in manifest schema v2 before results are observed: four development and eight
locked tasks from each OpenML suite.

## Per-task workflow

For every task, the runner executes sequentially with one worker:

1. Evaluate a deterministic dummy anchor on the first three official OpenML folds.
2. Evaluate the fixed linear/logistic no-search baseline on the same folds.
3. Run four seeded, single-worker Optuna trials for linear/logistic regularization, histogram
   gradient boosting, and Extra Trees.
4. Compare each best candidate with the linear baseline using a paired, direction-aware bootstrap.
5. Promote a candidate only when its confidence interval clears zero; otherwise retain linear.
6. Persist specifications, provenance, fold results, run manifests, studies, comparisons, failures,
   task summaries, and the resumable overall summary.

The default protocol permits 1,800 seconds per family study, uses seed 42, and runs no hosted model
calls. Histogram boosting uses ordinal categorical encoding to avoid dense one-hot expansion;
Extra Trees uses the standard leakage-safe pipeline. All model execution remains subject to the
typed specification and single-worker implementation.

Locked execution additionally routes every anchor, baseline, and candidate trial through the
non-root Docker worker. Its cache is read-only, network is disabled, resources and wall time are
enforced externally, and output is staged until its run manifest and artifact hashes verify. The CLI
forces this backend for `benchmark-run locked`; native execution is development-only.

## Cross-task normalization

For a higher-is-better metric, the baseline anchor gap is `linear - dummy`; for a lower-is-better
metric it is `dummy - linear`. The agent improvement is the direction-correct champion-minus-linear
gain divided by the absolute anchor gap (with a `1e-12` floor). Thus one normalized unit represents
the task-specific improvement already achieved by moving from dummy to linear, and raw RMSE scale
cannot dominate ROC-AUC or log-loss tasks.

The release report publishes the median normalized improvement, improved-task fraction, and a
seeded 10,000-resample task-level bootstrap 95% confidence interval. Negative and inconclusive
outcomes are retained. Development tasks may be used for engineering; locked tasks are executed
only after protocol freeze.

## Resumption and failure evidence

Every completed run is hash-verified before reuse. Optuna studies lock their trial count, folds, and
seed, and resume from SQLite without exceeding the original trial budget. A completed task summary
is accepted only when its protocol SHA-256 matches the active protocol. Task failures are persisted
individually and included in the overall summary; they do not erase results from other tasks. The
CLI exits nonzero whenever any requested task fails.

`benchmark-v1` is retained as immutable negative development evidence and included only boosting
and Extra Trees candidates. ADR 0001 introduced `benchmark-v2`, which adds bounded optimized
linear/logistic regularization while retaining the fixed regularization-1.0 model as the no-search
baseline. The identifier is part of the protocol hash and output path, so results cannot mix.

The completed `benchmark-v2` development result has positive median normalized improvement
`0.0022815529` across eight tasks, with a seeded task-bootstrap 95% interval
`[0.0, 0.7756325389]`. Four tasks promote a challenger. Because the interval includes zero and this
is development evidence, no locked or population-level superiority claim follows from this result.

```powershell
experimentforge benchmark-run development
experimentforge benchmark-run locked
```

The full release gate additionally requires the diagnosis/repair-versus-planner-only ablation and
all resource-ceiling evidence; this performance protocol does not substitute for those evaluations.
