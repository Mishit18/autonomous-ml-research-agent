# Observability and operational reporting

The FastAPI control plane exposes Prometheus metrics on `/metrics`: request totals by method,
template route and status; request-duration histograms; and in-progress request count. Every HTTP
response carries an `X-Trace-ID`, preserving a valid caller value or generating a UUID. Audit events
provide campaign-level trace sequence, node, action, outcome, detail, and UTC timestamp.

Every isolated worker outcome records exit status, timeout state, captured stdout/stderr, elapsed
wall time, utilization sample count, maximum observed Docker CPU percentage, and peak observed
memory bytes. A background sampler uses `docker stats --no-stream`; it is best-effort and cannot
change worker success or failure. Missing telemetry therefore never turns a failed run into success,
and the operational release report requires at least one real sample.

`experimentforge report-operations` first verifies every run artifact digest, then combines the
worker outcome, typed resource specification, and fold-level result into a versioned JSON report.
It reports total fit/predict latency, wall latency, CPU/memory utilization, allocated ceilings,
timeout state, hosted cost, and lifetime cap. The report fails if memory, CPU allowance (with a 5%
measurement tolerance), timeout, or hosted-cost ceiling is exceeded.

The committed release sample is `reports/evidence/evaluation/operations-v1.json`. It uses the exact
immutable locked worker image and a three-fold Airfoil linear run:

- worker wall time: `2.9947 s`;
- total measured fit/predict time: `0.0362 s` / `0.0061 s`;
- maximum sampled CPU: `128.78%` under a two-core allowance;
- peak sampled memory: `83,246,448` bytes (`3.88%` of 2 GiB);
- hosted cost: USD `0.00` under the USD `5.00` lifetime cap; and
- artifact hashes and resource ceilings: verified/pass.

One sample is sufficient for the release smoke but not capacity planning. Longer production runs
should retain more samples and export Prometheus data to a durable monitoring backend.
