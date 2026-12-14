# ADR 0001: Add optimized linear regularization after benchmark-v1

- Status: implemented as `benchmark-v2`
- Date: 2026-12-14
- Decision owners: project owner and ExperimentForge implementation

## Context

The frozen eight-task `benchmark-v1` development run completed all tasks but achieved median
normalized improvement `0.0` with a 95% bootstrap interval `[0.0, 0.1145]`. The candidate set
contained only histogram gradient boosting and Extra Trees. The conservative paired-bootstrap
selector retained the fixed linear baseline on six tasks. Four of those tasks were strongly suited
to linear models, so the agent had no candidate representing its regularization hypothesis even
though bounded linear optimization already exists in the system.

## Decision

The next development protocol will add a seeded four-trial optimized linear/logistic candidate while
keeping the fixed regularization-1.0 linear model as the no-search baseline. The same official folds,
paired bootstrap, task normalization, trial limits, seed, and conservative promotion rule remain.
The new protocol receives a distinct protocol identifier and output directory. Locked tasks remain
unopened until the revised protocol and enforceable isolated per-trial timeout are frozen.

## Consequences

- The negative benchmark-v1 result remains immutable and public.
- Search gets a fair opportunity to improve tasks whose appropriate model class is linear.
- Additional compute is bounded to four trials per task and uses the existing allowlisted search
  space (`regularization` only; `max_iter` remains bounded).
- No numeric release threshold is changed.
- Results from the two protocols must not be pooled or compared without their protocol hashes.

## Observed development result

`benchmark-v2` completed all eight development tasks with zero failures and zero hosted-model cost.
The conservative selector promoted optimized linear models on ISOLET and SocMob, histogram gradient
boosting on Connect-4, and Extra Trees on Cars. Median normalized improvement increased from `0.0`
to `0.0022815529`; four of eight tasks improved. The seeded task bootstrap 95% interval is
`[0.0, 0.7756325389]`, so the result does not establish population-level significance. Locked tasks
remain unopened pending enforceable per-trial isolation and protocol freeze.
