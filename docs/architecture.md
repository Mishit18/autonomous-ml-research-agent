# Architecture

ExperimentForge separates its control plane from experiment execution.

1. FastAPI, Streamlit, and the CLI submit campaigns to a checkpointed LangGraph orchestrator.
2. A durable SQLite LangGraph checkpointer stores campaign state and audited control events; Optuna
   and the hosted-cost ledger use separate transactional SQLite stores.
3. The controller validates declarative experiment specifications before dispatch.
4. Workers receive an immutable dataset reference and a dedicated workspace, have bounded
   resources, and run without network access.
5. MLflow stores parameters, metrics, provenance, models, and artifacts.
6. Reports cite immutable artifact identifiers rather than unverified agent prose.

The reasoning provider may propose schema-constrained hypothesis narratives. A deterministic policy
compiler alone creates executable plans. Provider output can never select parameters, resources,
paths, tools, or commands; it also never computes authoritative metrics or approves exceptions.

## Deterministic research layer

- Cached ARFF files are validated against pinned file and schema digests.
- OpenML train/test row IDs are loaded directly; partitions must be complete, disjoint, and nonempty.
- Profiling records missingness, cardinality, constants, duplicates, target-copy evidence,
  identifier-like fields, conflicting duplicate labels, and feature overlap across partitions.
- Imputation, scaling, and categorical encoding are fitted inside the scikit-learn pipeline on each
  training partition, never globally before splitting.
- Dummy and linear baselines establish reproducible reference scores before agent-driven search.

## Typed experiment compiler

An `ExperimentSpec` is validated before fitting. Model families have separate bounded parameter
schemas; unknown keys and out-of-range values fail closed. The compiler supports dummy, linear,
Random Forest, Extra Trees, histogram gradient boosting, and bounded PyTorch MLP pipelines.

Each run receives a new workspace under the configured root and atomically writes:

- the normalized specification;
- Python, platform, package, dataset, split, and schema provenance;
- running, completed, or failed state;
- fold-level and aggregate results;
- SHA-256 records for generated artifacts.

Existing nonempty workspaces cannot be reused. A failure preserves its exception class and message
for the future diagnosis-and-repair workflow.

Agent-dispatched runs use the Docker worker boundary described in
[`safe-execution.md`](safe-execution.md). The native engine remains available for development, but
does not count as isolated execution evidence.

The control-plane lifecycle is implemented as a typed, SQLite-checkpointed LangGraph state machine.
Its bounded transitions, recovery behavior, approvals, controls, and audit contract are described
in [`agent-workflow.md`](agent-workflow.md).

Application-owned control metadata is migrated transactionally under an explicit schema version.
Startup applies missing ordered migrations idempotently and rejects unknown future versions rather
than opening a database with incompatible semantics. LangGraph and Optuna retain their own
library-managed storage schemas.

Reasoning is provider-neutral: Ollama is the loopback-only local default, CI uses a deterministic
mock, and hosted inference is fail-closed behind enablement, a key, an injected transport, atomic
pre-call reservation, and the USD 5 lifetime ledger. See [`providers.md`](providers.md).
The operational graph persists validated advice and records its provider in the hypothesis bundle.
The prompt marks profile evidence as untrusted, structured output rejects unknown fields, required
hypothesis IDs must match exactly, and executable specifications remain byte-identical to the
deterministic template.

Hypothesis and plan contracts, evidence-based policy validation, deterministic diagnosis, and
allowlisted bounded repairs are documented in
[`planning-and-repair.md`](planning-and-repair.md).

Reports and model cards use hash-verified claim-level citations and non-overwritable JSON/Markdown
bundles as described in [`reporting.md`](reporting.md).

The operational graph stores no live dataframe, estimator, provider, or worker object in a
checkpoint. State contains typed experiment specifications and safe artifact-relative references;
runtime services are reconstructed from pinned configuration after restart. The semantic contract
graph remains separately mode-tagged for deterministic policy evaluation.

## Optimization and experiment tracking

Optuna studies use seeded TPE sampling, SQLite persistence, one worker, an explicit timeout, a fixed
trial cap, and a fixed number of official splits. Study identity is stable across process restarts.
The original trial, split, and seed budget is stored as a study attribute; changing it during resume
is rejected instead of silently expanding the search.

MLflow uses a SQL-compatible metadata backend and a separately configured artifact root. A study is
a parent run and each trial is a child run. Parameters, aggregate and fold metrics, dataset hashes,
workspace references, failures, and artifacts are recorded. The deterministic mock/CI path needs no
external tracking service.

The isolated operational engine performs tracking in the control plane after verifying and
publishing worker artifacts. It writes the tracking run ID back to the local run manifest, backfills
an interrupted registration during recovery, and uses experiment-ID deduplication to avoid creating
duplicate MLflow runs across a crash window. Failed workers are registered without publishing their
staging output. Completed and failed release-evidence runs record `hosted_cost_usd=0` directly in
MLflow; hosted reasoning remains disabled for the release.

Candidate comparisons operate on identical `(repeat, fold)` pairs. Metric direction is normalized so
positive deltas always favor the challenger, and seeded paired bootstrap intervals distinguish a
clear improvement from an inconclusive score difference.

The optional PyTorch backend provides a bounded tabular MLP. Its typed contract caps layer count,
width, epochs, batch size, dropout, weight decay, and patience. CPU is the default; CUDA requires an
explicit request, and a process-wide semaphore permits only one GPU fit at a time. Seeded,
single-process data loading keeps locked evaluation reproducible.

## Trust boundaries

- Dataset acquisition is the only routine component allowed to access OpenML.
- Control-plane services communicate on an internal application network.
- Experiment workers cannot access the network.
- Hosted inference is disabled by default and requires a key, enable switch, cost reservation, and
  available lifetime budget.
- All orchestration tools consume typed input and emit auditable typed output.

