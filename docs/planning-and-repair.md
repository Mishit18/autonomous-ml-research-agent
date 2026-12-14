# Planning, diagnosis, and repair

The decision layer exchanges typed data, never generated code or shell commands.

## Hypotheses and plans

Each hypothesis has a stable ID, category, testable statement, rationale, expected direction,
priority, and evidence references. Each planned experiment refers to one hypothesis and embeds a
fully validated `ExperimentSpec`, official-split limit, bounded optimization allowance, and—only
when needed—an exceptional-resource reason.

The deterministic planner begins with measured baselines and proposes structurally different,
bounded challengers. The current default pair is histogram gradient boosting and Extra Trees. It
uses task-appropriate metrics and generates unique campaign-confined workspaces.

Plan policy fails closed when:

- target-copy or split-overlap evidence is critical;
- trials exceed the remaining experiment budget;
- a specification changes the pinned dataset identity;
- a workspace leaves the campaign namespace;
- a dummy baseline is presented as a challenger;
- exceptional CPU, RAM, timeout, or GPU use lacks a reason.

Exceptional plans validate successfully only with `requires_approval=true`; the LangGraph policy
node then pauses until an identified reviewer approves them.

## Failure diagnosis

The rule engine classifies timeout, memory, convergence, numerical, data-contract, policy, and
unknown failures using structured worker evidence. Timeout, memory, convergence, and numerical
failures may receive one narrowly allowlisted repair. Data-contract, policy, and unknown failures
are non-repairable and return the original specification object unchanged.

Repairs never expand wall-time, memory, CPU, GPU, or experiment budgets. Complexity repair only
reduces known parameters such as tree count, iterations, epochs, width, layers, and batch size.
Numerical repair enables scaling and adjusts only bounded regularization or learning rate. The
result is revalidated as a complete `ExperimentSpec` before execution.

The graph separately caps repairs per run, so classification as repairable cannot create an
unbounded loop.
