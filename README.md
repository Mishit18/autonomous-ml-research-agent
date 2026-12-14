# ExperimentForge

ExperimentForge is a constrained autonomous ML research agent for reproducible tabular
classification and regression. It profiles data, detects leakage, proposes testable hypotheses,
runs bounded experiments, diagnoses failures, compares candidates statistically, replays the
winning run, and produces claims linked to artifacts.

The project is local-first, requires no private data, and is not a cybersecurity product.
Experiment workers are deliberately restricted to approved per-run workspaces and execute without
network access. The default reasoning provider is deterministic and offline; Ollama is the local
runtime target. Hosted providers are optional, disabled by default, and capped at a lifetime $5.

## Current status

Foundation implementation is in progress. The public `v1.0.0` release is governed by the acceptance
contract in [`docs/acceptance-contract.md`](docs/acceptance-contract.md).

## Development

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
ruff check .
mypy
experimentforge validate-config
```

All required CI tests run without API keys, Ollama, a GPU, or network access.

