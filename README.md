# ExperimentForge

ExperimentForge is a constrained autonomous ML research agent for reproducible tabular
classification and regression. It profiles data, detects leakage, proposes testable hypotheses,
runs bounded experiments, diagnoses failures, compares candidates statistically, replays the
winning run, and produces claims linked to artifacts.

The project is local-first, requires no private data, and is not a cybersecurity product.
Experiment workers are deliberately restricted to approved per-run workspaces and execute without
network access. Ollama is the local reasoning default, while CI explicitly uses the deterministic
offline mock. Hosted providers are optional, disabled
by default, and capped at a lifetime $5.

## Quick start

```bash
git clone https://github.com/Mishit18/autonomous-ml-research-agent.git
cd autonomous-ml-research-agent
docker compose up --build --wait
```

Open the Streamlit operator UI at `http://127.0.0.1:8501` and FastAPI documentation at
`http://127.0.0.1:8000/docs`. Compose uses the deterministic offline provider, so this demo needs
no API key, hosted call, private dataset, or GPU. Follow the **[five-minute operator
demo](docs/demo.md)** to create a campaign, inspect audited checkpoints, exercise run controls,
compare candidates, and browse immutable artifacts. Stop it with `docker compose down`.

## Current status

The foundation, locked dataset layer, profiling/leakage checks, deterministic baselines, typed
experiment compiler, bounded Optuna search, MLflow-compatible tracking, statistical comparison,
bounded PyTorch MLP, isolated Docker workers, and the durable LangGraph control state machine are
implemented. Typed hypothesis/plan validation, deterministic bounded diagnosis/repair,
evidence-backed report export, and FastAPI/Streamlit operator interfaces are also implemented.
The schema-v2 operational LangGraph now invokes those real implementations through typed,
artifact-backed nodes; the deterministic semantic graph remains separately tagged for offline
contract evaluation. A committed isolated OpenML campaign demonstrates the complete profile-to-
report path with exact champion replay.
The committed benchmark manifest pins 24
OpenML tasks (12 CC18 classification and 12 CTR23 regression), their official split files, metadata,
licenses, and SHA-256 digests. Raw datasets are cached locally and are never redistributed by this
repository. The frozen benchmark-v2 protocol completed all 16 previously unopened locked tasks
without a failure. Its median normalized validation improvement over the fixed linear/logistic
baseline is `0.2282` (task-bootstrap 95% interval `[0.0576, 0.7099]`), with improvement on 14 of 16
tasks. A separate verifier reproduced the aggregate statistics and checked 320 artifact digests
across 80 completed workspaces. This is benchmark evidence, not a claim about every possible
tabular dataset. The public `v1.0.0` release remains governed by the acceptance contract in
[`docs/acceptance-contract.md`](docs/acceptance-contract.md).

## Development

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
ruff check .
mypy
experimentforge validate-config
experimentforge validate-manifest
experimentforge profile-task 125920
experimentforge run-baseline 125920 --family linear --max-splits 1
experimentforge optimize-task 361235 hist_gradient_boosting airfoil-study --trials 4 --max-splits 3
experimentforge execute-experiment 361235 mlp airfoil-mlp --parameters '{"max_epochs":10}' --max-splits 1
experimentforge replay-run 361235 airfoil-linear airfoil-linear-replay --max-splits 3
docker build -f docker/worker.Dockerfile -t experimentforge-worker:dev .
experimentforge execute-isolated 361235 linear airfoil-isolated artifacts/isolated-run --max-splits 1
experimentforge agent-start 361235 "Improve validated regression performance reproducibly."
experimentforge export-report report.json reports/evidence reports/generated/model-card
experimentforge compare-runs baseline.json challenger.json comparison.json
experimentforge benchmark-run development
experimentforge benchmark-verify reports/evidence/benchmarks/benchmark-v2/locked
experimentforge evaluate-locked
experimentforge-api
python -m streamlit run src/experimentforge/ui.py
```

The API binds to `127.0.0.1:8000` by default and the Streamlit UI connects to it locally. See
[`docs/interfaces.md`](docs/interfaces.md) for campaign controls, event streaming, comparisons,
artifact access, and deployment boundaries.

All required CI tests run without API keys, Ollama, a GPU, or network access.

## Documentation

- [Architecture](docs/architecture.md) and [agent workflow](docs/agent-workflow.md)
- [Benchmark protocol](docs/benchmark-protocol.md), [evaluation](docs/evaluation.md), and
  [reproducibility](docs/reproducibility.md)
- [Data card](docs/data-card.md), [system/model card](docs/system-card.md), and
  [limitations](docs/limitations.md)
- [Responsible use](docs/responsible-use.md) and [safe-execution trust boundary](docs/safe-execution.md)
- [API](docs/api.md), [operator interfaces](docs/interfaces.md), and [offline demo](docs/demo.md)
- [Observability and operational reporting](docs/observability.md)
- [Evidence-backed reporting](docs/reporting.md) and [architecture decisions](docs/adr/)
- [Technical report](docs/technical-report.md)

The checksum-pinned `locked-v1` evaluation contains 400 executable synthetic cases: 40 each for
diagnosis, leakage, planning, policy, repair, recovery, budgets, champion selection, reporting, and
end-to-end graph behavior. `experimentforge evaluate-locked` writes complete case-level evidence;
the corpus uses no private or real-user data.

To reproduce the one-time public-data acquisition and verify every cached byte:

```powershell
experimentforge build-manifest
experimentforge verify-cache
```

