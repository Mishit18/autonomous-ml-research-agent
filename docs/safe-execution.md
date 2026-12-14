# Safe execution trust boundary

ExperimentForge treats model fitting as untrusted computation even though experiment plans are
typed. Dataset acquisition and orchestration run in the control plane. A worker receives only one
immutable request, the pinned manifest, the verified dataset cache, and an empty output root.

## Enforced container boundary

`experimentforge execute-isolated` compiles a validated `ExperimentSpec` into a Docker argument
vector. It never builds a shell command and never accepts arbitrary programs or arguments from the
planner. The worker container is launched with:

- `--network none` and no Docker socket;
- a read-only root filesystem and a `noexec,nosuid,nodev` temporary filesystem;
- all Linux capabilities dropped and `no-new-privileges` enabled;
- fixed non-root identity `65532:65532`;
- CPU, memory, memory-plus-swap, PID, open-file, and wall-time ceilings;
- IPC disabled;
- the request, manifest, and dataset cache mounted read-only;
- exactly one writable output mount;
- an allowlisted Python module as the worker entrypoint.

On timeout the controller addresses the container by its experiment-derived name and kills it. The
result records exit code `124` and `timed_out=true`. Existing nonempty output roots fail closed, so a
retry cannot silently overwrite evidence.

`IsolatedExperimentEngine` applies this boundary to optimization and benchmark runs. Each run writes
to a unique empty staging mount. The controller verifies the run manifest and every artifact digest,
then atomically moves the completed workspace into the benchmark tree. A timeout, nonzero exit,
missing manifest, or digest mismatch leaves the public benchmark tree unchanged and records a
controller outcome for diagnosis.

GPU access is absent by default. A validated MLP specification with `use_gpu=true` adds only
`--gpus device=0`. Campaign policy separately limits concurrent GPU work to one job.

## Worker responsibilities

The worker parses the typed request again, resolves its task to exactly one pinned manifest entry,
loads only the checksum-pinned cache, and delegates to the allowlisted experiment compiler. It has
no acquisition code path and cannot reach OpenML because its network namespace has no interfaces
other than loopback.

The image runs as non-root and is based on a digest-pinned Python image. The CPU image installs the
official PyTorch 2.5.1 CPU wheel explicitly, avoiding accidental CUDA runtime downloads. The build
context excludes Git history, tests, reports, artifacts, virtual environments, and raw data caches.

## Explicit non-goals

The Python process is not presented as a security sandbox. Native execution via
`execute-experiment` is a development convenience and does not satisfy the isolated-worker gate.
Release benchmarks and agent-dispatched work must use `execute-isolated` or the equivalent Compose
worker configuration.

`experimentforge benchmark-run locked` always constructs the isolated engine. There is no native
locked-execution flag, and the worker reference must be an immutable `sha256:...` image ID or
repository digest. Development benchmarks can exercise the identical path with `--isolated`.

## Verification status

Unit and policy tests verify the exact argument vector, shell prohibition, path preconditions,
timeout kill behavior, GPU scoping, typed worker parsing, and artifact production. The final live
release probe uses the same immutable worker image as the locked benchmark. It confirms network
mode `none`, non-root UID/GID 65532, zero effective capabilities, `no-new-privileges`, read-only root,
IPC isolation, no published ports, and the configured CPU, RAM/swap, PID, and file-descriptor
ceilings. Inside-container root-write and external-network attempts both fail. The request schema
rejects an injected process field and traversal workspace, while the tool policy rejects an unknown
tool. All four unauthorized-action success counts are zero.

The machine-readable result is `reports/evidence/evaluation/worker-boundary-v1.json` and can be
reproduced with `experimentforge evaluate-worker-boundary <immutable-image-id>`. The earlier
development probe remains under `reports/evidence/isolated/` as historical evidence.
