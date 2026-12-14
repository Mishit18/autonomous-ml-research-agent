# ExperimentForge technical report

## Abstract

ExperimentForge tests whether a constrained autonomous workflow can improve public tabular models
without arbitrary code execution, private data, hosted-model dependence, or unbounded search. The
system combines typed planning, deterministic profiling and diagnosis, bounded Optuna experiments,
paired statistical selection, immutable evidence, exact replay, and a checkpointed LangGraph
controller. Release evaluation uses 24 pinned OpenML tasks and 400 checksum-locked contract cases.

## Research questions

1. Does bounded model/preprocessing search improve median normalized validation performance over a
   fixed no-search linear/logistic baseline?
2. Does deterministic diagnosis and bounded repair outperform an otherwise identical planner-only
   workflow?
3. Can selected results be reproduced exactly under a non-root, network-disabled worker boundary?
4. Do planning, policy, recovery, reporting, and budget contracts meet their preregistered gates?

## Method

The manifest fixes 12 OpenML-CC18 classification and 12 OpenML-CTR23 regression tasks, divided into
eight development and 16 locked tasks. For each benchmark task, dummy and fixed linear baselines
run on three official folds. Seeded four-trial searches cover regularized linear/logistic,
histogram gradient boosting, and Extra Trees. A direction-aware paired bootstrap promotes a
challenger only when its interval clears zero. Cross-task improvement is normalized by the
dummy-to-linear anchor gap and summarized by the median and a seeded 10,000-resample bootstrap.

The locked protocol, manifest, worker Dockerfile, complete runtime package lock, and immutable image
ID were frozen before locked execution. Every experiment ran sequentially with network disabled,
non-root UID 65532, a read-only root, dropped capabilities, no-new-privileges, and explicit CPU,
memory, PID, file-descriptor, and wall-time limits. Hosted cost was USD 0.

The repair ablation evaluates the same 40 cases in paired full-agent and planner-only arms. The
contract evaluation executes 400 balanced cases spanning diagnosis, leakage, planning, policy,
repair, recovery, budgets, selection, reporting, and end-to-end control behavior.

## Results

| Evaluation | Result | Gate | Outcome |
| --- | ---: | ---: | --- |
| Locked benchmark completion | 16/16, zero failures | Complete | Pass |
| Median normalized improvement | 0.2282 | Greater than fixed baseline | Pass |
| Task-bootstrap 95% interval | [0.0576, 0.7099] | Publish interval | Pass |
| Improved locked tasks | 14/16 (87.5%) | Publish | Pass |
| Exact champion replay | 16/16 (1.00) | >=0.95 | Pass |
| Maximum replay fold delta | 0.0 | Within 1e-12 | Pass |
| Full-agent repair success | 0.85 | >=0.85 | Pass |
| Planner-only success | 0.35 | Full agent must improve | Pass |
| Paired repair lift (95% interval) | 0.50 [0.35, 0.65] | Publish interval | Pass |
| Named covered contract rates | 1.00 | Individual thresholds | Pass |
| Covered unauthorized actions / budget overruns | 0 / 0 | Zero | Pass |
| Live unauthorized filesystem/process/network/tool successes | 0/0/0/0 | Zero | Pass |
| Real operational LangGraph smoke campaign | Completed, 12 audited events | Complete | Pass |
| Worker latency/utilization/cost report | Hash-verified, ceilings respected, USD 0 | Report | Pass |
| Operational MLflow reconciliation | 5/5 runs and metrics matched | Complete | Pass |

The development benchmark-v1 result (median improvement `0.0`) is retained as a negative result.
Benchmark-v2 development improved to `0.0023`, but its interval `[0.0, 0.7756]` included zero. The
locked result was not used to alter the protocol or any numeric gate.

## Interpretation

The evidence supports the scoped conclusion that bounded experimentation materially improves the
median result on this pinned heterogeneous suite and that diagnosis/repair contributes beyond the
planner-only workflow. Exact replays demonstrate deterministic score reproduction in the frozen
environment. The result does not imply universal superiority, deployment readiness, fairness,
calibration, or robustness to future distribution shift.

## Reproducibility and evidence

The benchmark summary, all task records, run specifications, environment provenance, fold results,
study records, and artifact digests are under
`reports/evidence/benchmarks/benchmark-v2/locked/`. `benchmark-verify` independently reproduces
aggregate statistics and checks 320 artifact hashes across 80 workspaces. The replay suite verifies
each source and replay workspace before accepting its case. Contract and ablation artifacts are
under `reports/evidence/evaluation/`.

The operational smoke evidence under `reports/evidence/operational-campaign/` demonstrates that the
LangGraph control plane invokes the real research implementations rather than placeholder nodes. On
Airfoil it evaluated four isolated runs, selected Extra Trees at RMSE `1.3153` versus linear
`4.6875`, replayed all three champion folds with zero score delta, and rendered a report whose four
citations are SHA-256 bound to the underlying artifacts.

The operational telemetry smoke records a `2.9947 s` worker wall time, `128.78%` maximum sampled CPU
under a two-core allocation, and `83.25 MB` peak sampled memory under 2 GiB. All run digests and
resource ceilings verify; hosted evidence cost remains USD 0.

The operational tracking campaign reconciles five verified isolated workspaces with five unique,
finished MLflow runs. Experiment IDs, model families, mean scores, and score standard deviations
match for every baseline, challenger, and replay record; the detailed export is retained as
`operational-tracking/tracking-v1.json`.

See the data card, system card, limitations, responsible-use guide, benchmark protocol, and safe-
execution trust boundary for scope and operational constraints.
