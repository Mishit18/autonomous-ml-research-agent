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
