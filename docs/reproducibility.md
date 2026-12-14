# Reproducibility

## Supported paths

CI and the Docker Compose CPU smoke path target Linux with Python 3.11. Native Windows development
is supported with PowerShell. NVIDIA execution is optional and limited to one validated MLP job; no
GPU is required for release evidence.

## Install and deterministic checks

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check .
mypy
pytest --cov --cov-report=term-missing
experimentforge validate-config
experimentforge validate-manifest
experimentforge evaluate-locked
```

Set `EXPERIMENTFORGE_PROVIDER=mock` for offline deterministic reasoning. No API key is needed.

## Data and benchmark

```powershell
experimentforge build-manifest
experimentforge verify-cache
experimentforge benchmark-verify reports/evidence/benchmarks/benchmark-v2/locked
```

Raw OpenML bytes are not committed. The manifest and verifier fail closed on changed files, task
membership, protocol hashes, per-task summaries, aggregate arithmetic, or run artifact digests.
Re-running the locked benchmark requires the exact frozen worker image recorded in
`data/benchmarks/benchmark-v2-freeze.json`.

## Deployment smoke

```powershell
docker compose config --quiet
docker compose up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health -UseBasicParsing
docker compose down
```

Only loopback API/UI ports are published. Benchmark timing is observational; scores, hashes, task
membership, fold identities, and gate outcomes are the reproducibility targets.
