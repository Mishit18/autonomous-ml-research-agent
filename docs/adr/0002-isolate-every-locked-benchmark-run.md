# ADR 0002: Isolate every locked benchmark experiment

- Status: accepted and implemented
- Date: 2026-12-14
- Decision owners: project owner and ExperimentForge implementation

## Context

Optuna's study timeout prevents new trials after the study deadline, but it does not preempt a model
fit already running in the optimizer process. The native development runner therefore cannot prove
the release requirements for hard wall-time enforcement, network denial, process limits, or
workspace confinement. Opening the locked task split through that path would create evidence that
does not satisfy the release trust boundary.

## Decision

Every fixed baseline and optimization trial in a locked benchmark runs through
`IsolatedExperimentEngine`. The CLI selects this engine automatically whenever the partition is
`locked`; there is no option that enables native locked execution. Development runs may explicitly
select the same boundary with `--isolated`.

For each experiment, the adapter:

1. creates a unique empty staging root;
2. launches the existing non-root, network-disabled Docker worker with CPU, memory, PID, filesystem,
   capability, and wall-time limits;
3. records the worker outcome in the controller audit directory;
4. rejects timeouts, nonzero exits, missing manifests, and digest-invalid artifacts;
5. atomically publishes the completed workspace only after all recorded hashes verify.

The per-run timeout is copied into the typed `ExperimentResources` contract. The statistical study
budget remains seeded, single-worker, trial-limited, and resumable.

## Consequences

- A hung fit is killed by container name and cannot hold the optimizer indefinitely.
- Partial, failed, timed-out, or falsely successful output never becomes a benchmark workspace.
- Data acquisition remains outside the worker and the cache is mounted read-only.
- The locked benchmark now requires Docker and a current worker image.
- Locked execution rejects mutable tags and accepts only an image ID or repository digest with a
  full SHA-256 value.
- Machine-local controller requests, outcomes, staging remnants, and Optuna databases remain
  operational audit state; portable completed artifacts remain the public benchmark evidence.
- The untouched locked split remains unopened until the full protocol and image identity are frozen.
