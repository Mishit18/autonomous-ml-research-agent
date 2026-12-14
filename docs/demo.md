# Demo

## Five-minute offline operator demo

1. Start the reproducible CPU stack with `docker compose up --build --wait`.
2. Open `http://127.0.0.1:8501` and confirm the API health indicator.
3. Create a campaign for a pinned task. The default Compose provider is the deterministic mock, so
   no API key or hosted call is required.
4. Inspect the checkpointed status and audited events; pause/resume or cancel from the run controls.
5. Browse confined artifacts and submit a statistical comparison through the UI.
6. Stop the stack with `docker compose down`.

For an evidence-only command-line demo that does not rerun expensive fitting:

```powershell
experimentforge benchmark-verify reports/evidence/benchmarks/benchmark-v2/locked
experimentforge evaluate-contract-gates
experimentforge evaluate-repair-ablation
```

Expected headline outputs are 16 verified locked tasks with median normalized improvement `0.2282`,
all covered contract metrics at `1.0` with zero covered unauthorized actions/budget overruns, and
diagnosis/repair success `0.85` versus planner-only `0.35`. Scope exclusions remain part of each
artifact and should be shown during the demo.
