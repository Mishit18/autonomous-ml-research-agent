# Checkpointed research workflow

ExperimentForge uses LangGraph 1.x with a SQLite checkpointer. Each campaign is keyed by its UUID,
and every node transition is durable before the next node runs. Reopening `CampaignGraph` against
the same database reconstructs the last validated state without replaying completed nodes.

```text
control
  ├─ pause/cancel → terminal checkpoint
  └─ continue
       → profile → leakage → baseline → hypothesize → plan → policy
                                                          ├─ approval required → pause
                                                          └─ allowed → execute
                                                                       ├─ failure → diagnose → repair ─┐
                                                                       │                              │
                                                                       └─ success → compare → verify → report → complete
```

## State and budgets

`CampaignState` schema v2 is a versioned Pydantic contract with an explicit v1 checkpoint migration.
Unknown fields are rejected. It records the task,
objective, current phase, requested control action, completed nodes, experiment and repair counts,
approval state, typed candidate specifications, confined artifact references, selection/replay
outcome, report reference, execution mode, and a sequence-numbered audit trail.

`GraphBudget` caps experiments, repairs, and graph steps. Each execution and repair consumes its
budget before work is attempted. A limit produces a failed checkpoint and a denied audit event;
limits are never silently expanded. Repair routing is bounded and non-repairable failures fail
closed.

## Idempotency and recovery

Deterministic nodes record their phase in `completed_nodes` and return no update when revisited.
External experiment execution uses experiment-specific, non-overwritable workspaces, so a recovery
can inspect a prior result rather than duplicate a side effect. The graph tests close the SQLite
connection while awaiting approval, open a new graph instance, recover the checkpoint, and finish
without duplicating earlier nodes.

## Human control

- `agent-start` starts a new campaign.
- `agent-status` reads its durable state.
- `agent-resume` continues a paused campaign.
- `agent-cancel` permanently cancels a nonterminal campaign.

Exceptional plans pause at the policy node. Resuming them with approval requires a nonempty
approver identity, which is persisted and cited in the policy audit event. Terminal campaigns
cannot be resumed, paused, or cancelled.

## Tool policy

Graph nodes name tools from a closed literal allowlist. Authorization occurs while the graph is
built and unknown names raise before dispatch. Tool events record node, action, outcome, timestamp,
sequence, and detail.

Two explicitly tagged modes share the control contract. `semantic` is the deterministic offline
contract harness used by the 400-case suite. `operational` connects every node to the real artifact-
backed implementations: pinned task loading, profiling and split-overlap detection, dummy/linear
baselines, schema-constrained provider advice plus deterministic plan compilation and validation,
per-candidate isolated execution,
diagnosis/repair, paired comparison, exact isolated replay, and citation-verified report export.
Mode mismatch fails before graph invocation, so an operational checkpoint cannot be resumed through
the semantic harness.

Run a real isolated campaign with:

```powershell
experimentforge agent-start 361235 `
  "Improve validation performance with reproducible evidence." `
  --operational `
  --reasoning-provider ollama `
  --worker-image <worker-image-or-immutable-id>
```

Ollama is the local default. CI and offline replay select `--reasoning-provider mock`; the mock uses
the same typed response and policy boundary without a network call. Advice may change narrative
hypotheses only. Dataset identity, preprocessing, model families, parameters, paths, resources, and
budgets are compiled deterministically and then validated before execution.

Each candidate is one checkpointed loop iteration. Plan length, experiment count, repair count,
graph steps, resources, and wall time remain bounded. Artifact-producing operations are idempotent:
on recovery they verify and reuse an existing immutable run instead of overwriting or duplicating it.
Operational runs are registered in the local MLflow-compatible SQLite store only after worker output
passes digest verification. A published run missing its tracking ID is backfilled during recovery;
the tracker deduplicates retries by immutable experiment ID. Worker failures are tracked from the
confined staging directory and never cause unverified output to be published.
