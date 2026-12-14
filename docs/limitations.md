# Limitations

- Benchmark evidence covers 24 pinned OpenML tasks and three official folds per benchmark run. It
  does not establish performance across every tabular problem or under temporal distribution shift.
- Candidate selection is intentionally narrow and bounded. It may miss stronger configurations,
  feature engineering, calibration, or specialized estimators.
- Paired comparisons use only three fold observations per task. Cross-task bootstrapping communicates
  suite uncertainty but does not create a universal population claim.
- Profiling detects defined structural leakage patterns, not every semantic or temporal leakage mode.
- Repair handles an allowlisted fault taxonomy. Unknown, data-dependent, or infrastructure failures
  may correctly terminate without repair.
- The local reasoning quality depends on the installed Ollama model. Deterministic mock evidence
  tests contracts, not natural-language intelligence.
- SQLite is appropriate for the local single-controller release, not a horizontally scaled,
  multi-region control plane.
- Container restrictions reduce worker authority but are not a formal isolation proof. The Python
  process and Docker daemon are not treated as hostile multi-tenant security boundaries.
- The UI is an operator console, not a hardened multi-user product. Authentication, tenant
  isolation, and role-based authorization are not included in v1.
- Fairness, calibration, explainability, privacy, and downstream impact are dataset- and domain-
  specific and are not inferred from aggregate benchmark performance.
