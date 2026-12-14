# ADR 0004: Accept the locked benchmark-v2 result

- Status: accepted
- Date: 2026-12-14

## Context

ADR 0003 froze the benchmark-v2 protocol, manifest, worker source, runtime lock, and immutable image
before the locked partition was opened. The release contract requires evidence that the agent
improves median normalized validation performance over a fixed no-search baseline. Numeric gates
may not be weakened after observing locked results.

## Decision

Accept the completed locked run as the release performance evidence for this gate. All 16 pinned
locked tasks completed sequentially with zero failures. The observed median normalized improvement
is `0.22815964559605217`; a seed-42, 10,000-resample task bootstrap gives a 95% interval of
`[0.057574728438061856, 0.709940099199144]`. Fourteen of 16 tasks have positive normalized
improvement.

The evidence verifier confirms:

- exact membership of the 16 manifest-locked tasks;
- one consistent frozen protocol digest;
- equality of every per-task file and its aggregate representation;
- exact reproduction of the median, bootstrap interval, and improved-task fraction; and
- 320 matching artifact digests across 80 completed experiment workspaces.

The authoritative artifacts are `reports/evidence/benchmarks/benchmark-v2/locked/summary.json` and
`verification.json`. No hosted model was called, so hosted evidence cost is USD 0.

## Consequences

The fixed-suite performance-improvement gate passes without changing its protocol or target. The
result supports a claim about these pinned OpenML tasks under benchmark-v2. It does not prove
superiority on all future datasets, and the comparatively wide task-bootstrap interval must remain
visible. Exact champion replay, OS-boundary probes, complete release documentation, and the final
clean deployment/CI audit remain separate gates.

The exact-replay gate was subsequently evaluated without changing this decision: all 16 champion
replays agreed exactly. Its evidence remains separate under the locked benchmark `replay/` tree.
