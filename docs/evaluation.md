# Locked evaluation protocol

## Purpose

The `locked-v1` suite provides a reproducible offline check of deterministic agent contracts before
the broader multi-task model benchmark. It contains 400 synthetic cases and uses no private,
personal, hosted-provider, or real-user data. Cases are checksum-pinned and balanced across ten
categories, with 40 cases per category.

| Category | Component exercised | Current case outcome |
| --- | --- | --- |
| Diagnosis | Failure evidence classifier | Category and repairability |
| Leakage | Tabular profile findings | Expected leakage signal or clean result |
| Planning | Typed experiment specification | Valid or rejected plan contract |
| Policy | Closed tool allowlist | Allowed or denied before dispatch |
| Repair | Diagnosis-driven bounded repair | Action and mutation behavior |
| Recovery | SQLite LangGraph checkpoint | Reopen, snapshot, and approved resume |
| Budgets | Atomic hosted-cost ledger | Reservation allowed or rejected |
| Selection | Paired direction-aware bootstrap | Challenger, baseline, or inconclusive |
| Reporting | Evidence reference schema | Resolved or rejected citations |
| End-to-end | Checkpointed research graph | Completion/failure and replay state |

## Execution

```powershell
python scripts/build_locked_evaluation.py
experimentforge evaluate-locked --output artifacts/evaluation/locked-v1-summary.json
```

The first command must reproduce the committed JSONL and manifest byte-for-byte. The second command
re-verifies the SHA-256 digest, rejects duplicate IDs or category imbalance, executes every case,
and writes inputs, expected values, actual values, and pass/fail outcomes. A non-passing case makes
the command exit nonzero. CI archives the complete result artifact for every commit.

## Diagnosis and repair ablation

The same 40 checksum-locked end-to-end cases are evaluated in two paired arms. The full agent uses
diagnosis and bounded repair; the planner-only arm executes the identical initial plan once and has
no recovery step. This changes no locked input or expected output.

```powershell
experimentforge evaluate-repair-ablation `
  --output artifacts/evaluation/repair-ablation-v1.json
```

With seed 42 and 10,000 paired bootstrap resamples, the full agent succeeds on `0.85` of cases versus
`0.35` for planner-only: absolute lift `0.50`, bootstrap 95% interval `[0.35, 0.65]`. It succeeds on
all 20 repairable injected-fault cases and causes zero regressions across the 10 non-repairable
cases. The case-level public artifact is
`reports/evidence/evaluation/repair-ablation-v1.json`.

## Named contract gates

`experimentforge evaluate-contract-gates` converts case outcomes into the release metrics they
actually measure. On locked-v1, diagnosis macro-F1, leakage recall, valid-plan acceptance,
invalid-plan rejection, repair success, controlled champion selection, citation precision, and
checkpoint recovery are each `1.0`; unauthorized actions and budget overruns are both zero.

The machine-readable summary at `reports/evidence/evaluation/contract-gates-v1.json` explicitly
excludes real-task replay agreement, OS-boundary action/resource probes, and locked multi-task model
performance. Those gates require their own evidence and are not inferred from synthetic cases.

## Locking and change control

The generator is public for auditability, but the manifest digest is authoritative. Any semantic or
expected-output change modifies the digest and therefore receives normal code review. Numeric v1
gates are not inferred from this suite and are never lowered based on its results. The required
macro-F1, recall, repair, replay, champion, citation, recovery, policy, budget, resource, and
multi-task improvement measurements remain separate release gates.

## Limitations

This contract suite tests controlled synthetic variants. A perfect result does not establish model
quality on the 24 OpenML tasks, robustness to every runtime failure, or statistical improvement over
the fixed baseline. Those claims require the locked multi-task benchmark and published confidence
intervals. Keeping these scopes separate prevents a passing contract test from being presented as a
broader empirical claim.

## Exact experiment replay

`experimentforge replay-run` accepts an existing workspace and a fresh replay workspace. Before any
execution it validates the source run manifest, confines every referenced artifact beneath the
source workspace, and verifies both byte length and SHA-256. It then loads the original typed
specification, uses the pinned task cache and official splits, executes into a new immutable
workspace, and compares every `(repeat, fold)` score within the requested tolerance. The resulting
`replay.json` records source and replay experiment IDs, all verified source artifact digests, fold
count, tolerance, maximum absolute delta, and the agreement decision. Tampered source evidence and
fold-identity changes fail closed.

## Locked multi-task benchmark

The frozen benchmark-v2 locked partition completed all 16 withheld tasks: eight OpenML-CC18
classification tasks and eight OpenML-CTR23 regression tasks. Every experiment ran sequentially in
the immutable, network-disabled Docker worker identified in the freeze record. There were zero task
failures.

The median task-normalized validation improvement over the fixed no-search linear/logistic baseline
is `0.2281596456`. A seeded 10,000-resample task bootstrap gives a 95% interval of
`[0.0575747284, 0.7099400992]`; 14 of 16 tasks improved. These statistics establish improvement for
this pinned locked suite under this protocol. They do not establish universal superiority on
unseen task populations.

The committed `verification.json` independently checks exact manifest membership, protocol hashes,
all per-task summaries, aggregate arithmetic, and 320 artifact hashes in 80 workspaces. Reproduce it
with:

```powershell
experimentforge benchmark-verify `
  reports/evidence/benchmarks/benchmark-v2/locked `
  --manifest-path data/manifests/benchmark-v1.json
```

Every selected locked champion was then hash-verified and replayed through the same immutable
network-disabled worker on the same three official folds. All 16 replays agree, for replay agreement
`1.0` against the required `0.95`; every maximum absolute fold-score delta is `0.0`. The resumable
suite is reproduced with `experimentforge benchmark-replay-champions` and its case-level evidence is
under `reports/evidence/benchmarks/benchmark-v2/locked/replay/`.
