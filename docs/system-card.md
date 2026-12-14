# System and model card

## System

ExperimentForge is a constrained autonomous ML research agent for public tabular classification and
regression. It profiles a pinned task, diagnoses leakage risks, proposes typed hypotheses and plans,
executes bounded allowlisted experiments, repairs recognized failures, compares paired fold scores,
selects a champion, replays it, and exports claims with artifact-level citations.

The reasoning provider is advisory. It cannot define executable code, shell commands, arbitrary
tools, authoritative metrics, or its own policy exceptions. CI uses a deterministic mock; Ollama is
the local default. Hosted inference is disabled without explicit configuration and is protected by
atomic reservation, a kill switch, and a USD 5 lifetime ceiling. Release evidence uses USD 0.

## Model families

The typed compiler supports dummy, linear/logistic, Random Forest, Extra Trees, histogram gradient
boosting, and a bounded PyTorch MLP. Optional LightGBM and XGBoost are not release dependencies.
Parameter schemas reject unknown and out-of-range values. Numeric/categorical preprocessing is
inside the fold-local pipeline. A process-wide semaphore allows at most one GPU MLP fit.

## Evaluation summary

- The 400-case locked contract suite reports `1.0` for diagnosis macro-F1, leakage recall,
  valid-plan acceptance, invalid-plan rejection, repair success, controlled champion selection,
  report citation precision, and checkpoint recovery; unauthorized actions and budget overruns are
  zero within that suite's explicitly stated scope.
- The paired diagnosis/repair ablation succeeds on `0.85` of 40 cases versus `0.35` for planner-only,
  an absolute lift of `0.50` with bootstrap 95% interval `[0.35, 0.65]`.
- The frozen 16-task locked benchmark has zero failures and median normalized validation improvement
  `0.2282` over fixed no-search linear/logistic baselines, with task-bootstrap 95% interval
  `[0.0576, 0.7099]`; 14 of 16 tasks improve.
- All 16 locked champions reproduce exactly in isolated three-fold replay, giving agreement `1.0`
  against the `0.95` release gate and maximum absolute fold-score delta `0.0`.

These are fixed-suite results, not guarantees for arbitrary datasets or business outcomes. Exact
artifact paths and exclusions are documented in `reports/evidence/README.md`.

## Intended use

The intended use is reproducible local ML experimentation, education, portfolio demonstration, and
research on bounded agent workflows using public data. A human remains responsible for task choice,
data rights, interpreting leakage findings, approving exceptional actions, and deployment decisions.

## Out-of-scope use

Do not use ExperimentForge for autonomous high-impact decisions, medical/legal/credit conclusions,
private data without governance, unsupervised production deployment, arbitrary code execution, or
cybersecurity scanning/exploitation. It is not a security sandbox and does not replace independent
model validation, fairness analysis, privacy review, or domain expertise.
