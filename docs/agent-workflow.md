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

`CampaignState` is a versioned Pydantic contract. Unknown fields are rejected. It records the task,
objective, current phase, requested control action, completed nodes, experiment and repair counts,
approval state, selection/replay outcome, report reference, and a sequence-numbered audit trail.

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
sequence, and detail. This graph currently establishes orchestration semantics; subsequent
milestones connect the deterministic profiling, leakage, experiment, comparison, and reporting
implementations to these allowlisted nodes.
