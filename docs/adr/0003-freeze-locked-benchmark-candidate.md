# ADR 0003: Freeze the locked benchmark release candidate

- Status: accepted
- Date: 2026-12-14
- Decision owners: project owner and ExperimentForge implementation

## Context

Benchmark-v2 produced positive median development improvement and the locked runner now enforces
per-run isolation. Executing untouched locked tasks still requires an immutable statistical
protocol, dataset manifest, source revision, worker environment, and image identity.

## Decision

`data/benchmarks/benchmark-v2-freeze.json` is the authoritative release-candidate freeze. It pins:

- the benchmark-v2 protocol hash;
- the 24-task manifest checksum and fixed development/locked assignments;
- the source commit containing the worker runtime lock;
- SHA-256 checksums for the Dockerfile and exact 112-package runtime lock;
- the immutable local worker image ID;
- the pinned pip and CPU PyTorch versions;
- a real checksum-pinned isolated smoke result with verified artifacts.

The locked run must use these values. A mismatch stops execution and requires a new freeze record;
it must never be silently accepted. The freeze records that the locked partition was unopened when
the decision was made.

## Consequences

- Mutable image tags cannot enter locked evidence.
- Package resolution cannot drift during a rebuild.
- Development evidence remains unchanged and is not pooled with locked evidence.
- Any source, data, protocol, Dockerfile, or runtime-lock change requires an explicit new candidate.
