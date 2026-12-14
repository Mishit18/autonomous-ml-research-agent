# v1.0.0 acceptance contract

The public release is complete only when the full acceptance contract below has reproducible
evidence. Targets cannot be silently lowered.

- At least 24 pinned OpenML tasks: 12 CC18 classification and 12 CTR23 regression.
- Typed, checkpointed, bounded agent workflow with pause, resume, cancel, and exact replay.
- Offline-by-default mock and local Ollama providers; optional hosted use has a hard lifetime $5 cap.
- Network-disabled, workspace-confined, resource-limited experiment workers.
- Deterministic baselines, tree ensembles, gradient boosting, and bounded PyTorch MLP models.
- MLflow experiment provenance and artifact tracking.
- FastAPI, Streamlit, and CLI interfaces.
- At least 400 locked evaluation cases.
- Diagnosis macro-F1 >= 0.90; leakage recall >= 0.95; valid-plan rate >= 0.95.
- Repair success >= 0.85; reproduction agreement >= 0.95; champion accuracy >= 0.90.
- Report citation precision >= 0.95; checkpoint recovery >= 0.95.
- Zero unauthorized tool/filesystem/process/network actions and zero budget overruns.
- Measurable improvement over no-search and planner-only ablations with bootstrap 95% intervals.
- Passing unit, integration, property, policy, regression, fault-injection, and end-to-end tests.
- Clean Docker Compose CPU deployment, green GitHub CI, archived evidence, and public `v1.0.0` tag.

Any proposed target change requires benchmark evidence, a committed architecture decision record,
and explicit owner approval.

Run `experimentforge audit-release` to cross-check the 14 machine-verifiable repository gates and
their exact evidence paths. The generated `reports/evidence/release-audit-v1.json` intentionally
lists CI status, the public tag/release, and attached release artifacts as external gates that must
be verified against GitHub after the release commit is pushed.

The checksum-pinned contract corpus and its execution protocol are documented in
[`evaluation.md`](evaluation.md). Its existence satisfies the case-count requirement only; the
individual numeric quality gates require separate scored benchmark evidence.

