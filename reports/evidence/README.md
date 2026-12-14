# Development evidence

These artifacts prove the first end-to-end data path against pinned public tasks. They are
development evidence, not the final locked benchmark.

## Commands

```powershell
experimentforge profile-task 125920 --output reports/evidence/task-125920-profile.json
experimentforge run-baseline 125920 --family dummy --max-splits 1 --output reports/evidence/task-125920-dummy.json
experimentforge run-baseline 125920 --family linear --max-splits 1 --output reports/evidence/task-125920-linear.json
experimentforge profile-task 361235 --output reports/evidence/task-361235-profile.json
experimentforge run-baseline 361235 --family dummy --max-splits 1 --output reports/evidence/task-361235-dummy.json
experimentforge run-baseline 361235 --family linear --max-splits 1 --output reports/evidence/task-361235-linear.json
```

Task 125920 is binary classification. On its first official OpenML fold, the dummy baseline scores
0.5000 ROC-AUC and the linear pipeline scores 0.6223. Its profile also identifies conflicting
duplicate feature groups and duplicate feature vectors crossing two official partitions.

Task 361235 is regression. On its first official fold, the dummy baseline scores 7.4780 RMSE and the
linear pipeline scores 4.8697. Lower RMSE is better.

Timing fields are observational and may vary by machine. Scores are the reproducibility targets.

## Typed experiment-engine evidence

The `executions/` directory contains canonical specifications, environment provenance, state,
results, artifact digests, and run records produced by the allowlisted compiler.

- Random Forest on task 125920 scores 0.5452 ROC-AUC. It is reproducible but worse than the 0.6223
  linear pipeline; this negative outcome is intentionally retained.
- Histogram gradient boosting on task 361235 scores 1.9774 RMSE, improving over the 4.8697 linear
  result on the same official fold.
- The bounded PyTorch CPU smoke run on task 361235 scores 27.1479 RMSE after ten epochs. This
  deliberately retained negative result validates execution and replay plumbing, not superiority.
- Independent replays of both configurations produced a score delta of exactly 0.0.

## Bounded optimization evidence

`studies/airfoil-hgb-study` contains a four-trial, three-fold histogram-gradient-boosting study.
The seeded search completed all four allowed trials and selected trial 3 at `1.5067` mean RMSE.
Re-running the same command reopened the persisted study and executed zero additional trials.

`studies/airfoil-linear-3fold` is the paired linear reference at `4.6875` mean RMSE. The committed
comparison uses 5,000 paired bootstrap resamples and a practical RMSE threshold of `0.1`:

- oriented mean improvement: `3.1808` RMSE;
- 95% interval: `[3.0229, 3.3635]`;
- improvement probability: `1.0`;
- decision: `challenger`.

`studies/airfoil-linear-3fold-replay-v1` is a hash-verified exact replay of that three-fold linear
reference. The replay verified all four source artifacts, assigned a distinct experiment identity,
preserved all three official fold identities, and recorded `0.0` maximum absolute score delta at a
`1e-12` tolerance in `replay.json`.

The local MLflow database is intentionally excluded from Git. It was queried after execution and
contained one finished study parent, four finished child trials sharing its parent ID, and a separate
finished linear reference run. Trial artifacts and the statistical comparison are committed here.

## Isolated worker evidence

`isolated/` contains a successful Linux-container replay of task 361235 and a live boundary probe.
The isolated linear run exactly matches the native `4.8696986295` RMSE reference while using a
non-root, network-disabled, capability-free, read-only-root worker with enforced resource limits.

## Evidence-backed report

`reports/airfoil-model-card/` contains the verified JSON and Markdown rendering of the development
Airfoil model card. Every claim points to a committed artifact and pinned SHA-256 digest.

## Multi-task development benchmark

`benchmarks/benchmark-v1/development/` contains the first frozen eight-task development benchmark.
All tasks completed without a failure and at zero hosted cost. Its median normalized improvement is
`0.0`, so it is explicitly retained as a negative protocol result and is not presented as satisfying
the release performance gate.

`benchmarks/benchmark-v2/development/` contains the frozen follow-up from ADR 0001. It adds bounded
linear/logistic regularization search, completes all eight tasks without failure or hosted cost, and
raises median normalized improvement to `0.0022815529`, with four of eight tasks improved. Its
task-level bootstrap 95% interval `[0.0, 0.7756325389]` includes zero. This is positive development
evidence, not a locked-test or population-significance claim.

`benchmarks/benchmark-v2/locked/` contains the first and only run of the frozen locked partition
authorized by ADR 0003. All 16 withheld tasks completed in the immutable isolated worker with zero
failures and zero hosted-provider cost. Median normalized improvement over the fixed no-search
linear/logistic baseline is `0.2281596456`, its seeded task-bootstrap 95% interval is
`[0.0575747284, 0.7099400992]`, and 14 of 16 tasks improved. `verification.json` independently
reproduces those aggregates and verifies 320 artifact hashes across 80 workspaces. ADR 0004 records
the interpretation and limitations.

The locked benchmark's `replay/` evidence hash-verifies and re-executes every selected champion in
the same immutable, network-disabled worker. All 16 three-fold replays agree exactly: agreement rate
`1.0` against the `0.95` gate and maximum absolute score delta `0.0` for every task. A second resume
invocation verified all persisted source/replay workspaces and launched no duplicate experiments.

`evaluation/repair-ablation-v1.json` compares the full diagnosis-and-bounded-repair graph with a
paired planner-only arm on the 40 checksum-locked end-to-end cases. Full-agent success is `0.85`
versus `0.35`, an absolute lift of `0.50` with a seeded bootstrap 95% interval `[0.35, 0.65]`.
Repair succeeds on all 20 repairable injected faults and introduces zero non-repairable regressions.

`evaluation/contract-gates-v1.json` reports the exact named metrics supported by the 400 cases.
Every covered rate is `1.0`, with zero unauthorized tool actions and zero budget overruns. Its
`excluded_release_gates` field prevents this contract result from being presented as proof of real
experiment replay, OS isolation, or locked OpenML performance.

`evaluation/worker-boundary-v1.json` is the final live least-authority check against the exact
immutable locked worker image. It records non-root identity, network and root-write denial, zero
capabilities, no-new-privileges, read-only root, IPC/port isolation, exact resource ceilings, fixed
worker entrypoint, request/traversal rejection, and unknown-tool rejection. Unauthorized filesystem,
process, network, and tool success counts are all zero.

`operational-campaign/` is a real schema-v2 LangGraph campaign on locked OpenML task 361235, not the
semantic contract harness. It completed profiling, leakage review, two baselines, two typed
challengers, paired comparisons, champion selection, isolated exact replay, and a citation-verified
report in 11 graph steps and four experiments. All model runs and the replay used the immutable
locked worker image. Extra Trees was selected at RMSE `1.3153` versus the fixed linear baseline
`4.6875`; replay maximum absolute fold delta is `0.0`. `campaign-state.json` preserves the 12-event
audit trail and every artifact reference.

`evaluation/operations-v1.json`, `utilization-smoke-outcome.json`, and `utilization-smoke/` form the
hash-verified latency/utilization/cost evidence. The immutable worker completed three Airfoil folds
in `2.9947 s`, sampled maximum CPU `128.78%` under two allocated cores, sampled peak memory
`83,246,448` bytes under 2 GiB, and used USD `0` hosted cost. The report verifies every run digest
and confirms all resource ceilings.

`operational-tracking/tracking-v1.json` cross-verifies a second complete operational campaign
against its local MLflow-compatible store. All five isolated runs (two baselines, two challengers,
and the champion replay) are finished, have unique tracking IDs, and match their digest-verified
workspace experiment IDs, model families, means, and standard deviations. The detailed per-run
export also verifies a directly tracked hosted cost of USD `0` for all five runs, and makes the
evidence inspectable without committing the transient SQLite control database.

`release-audit-v1.json` is the final repository-level evidence index. It passes all 14 locally
machine-checkable gates and records the exact manifest, evaluation, benchmark, replay, boundary,
operations, tracking, model, interface, documentation, scope, and version evidence used. GitHub CI,
the public `v1.0.0` tag/release, and attached release artifacts remain explicit external gates.

