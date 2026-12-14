# Architecture

ExperimentForge separates its control plane from experiment execution.

1. FastAPI, Streamlit, and the CLI submit campaigns to a checkpointed LangGraph orchestrator.
2. PostgreSQL stores campaign state, budgets, audit events, and checkpoints.
3. The controller validates declarative experiment specifications before dispatch.
4. Workers receive an immutable dataset reference and a dedicated workspace, have bounded
   resources, and run without network access.
5. MLflow stores parameters, metrics, provenance, models, and artifacts.
6. Reports cite immutable artifact identifiers rather than unverified agent prose.

The LLM may propose hypotheses and plans. It never computes authoritative metrics, approves its own
policy exceptions, constructs shell commands, or writes outside the approved workspace.

## Deterministic research layer

- Cached ARFF files are validated against pinned file and schema digests.
- OpenML train/test row IDs are loaded directly; partitions must be complete, disjoint, and nonempty.
- Profiling records missingness, cardinality, constants, duplicates, target-copy evidence,
  identifier-like fields, conflicting duplicate labels, and feature overlap across partitions.
- Imputation, scaling, and categorical encoding are fitted inside the scikit-learn pipeline on each
  training partition, never globally before splitting.
- Dummy and linear baselines establish reproducible reference scores before agent-driven search.

## Trust boundaries

- Dataset acquisition is the only routine component allowed to access OpenML.
- Control-plane services communicate on an internal application network.
- Experiment workers cannot access the network.
- Hosted inference is disabled by default and requires a key, enable switch, cost reservation, and
  available lifetime budget.
- All orchestration tools consume typed input and emit auditable typed output.

