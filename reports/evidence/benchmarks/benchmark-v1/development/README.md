# Benchmark-v1 development result

This directory is the complete public result of the frozen `benchmark-v1` development protocol on
eight manifest-v2 development tasks. It is development evidence, not locked-test evidence.

```text
Protocol SHA-256: 78ba9f8a542ba8aa805074cf41cd16f1aff8c8ea962eaf594a8731b2a0db4a5a
Tasks requested/completed: 8/8
Task failures: 0
Hosted inference cost: USD 0
Median normalized improvement: 0.0
Bootstrap 95% CI: [0.0, 0.1144721909]
Improved task fraction: 0.25
Elapsed time: 4232.9968 seconds
```

| Task | Metric | Fixed linear | Selected champion | Champion score | Normalized gain |
| ---: | --- | ---: | --- | ---: | ---: |
| 15 | ROC-AUC | 0.9946 | linear | 0.9946 | 0.0000 |
| 3481 | log-loss | 0.1440 | linear | 0.1440 | 0.0000 |
| 125920 | ROC-AUC | 0.6492 | linear | 0.6492 | 0.0000 |
| 146195 | log-loss | 0.5969 | histogram gradient boosting | 0.3808 | 0.8728 |
| 361253 | RMSE | 13.1456 | linear | 13.1456 | 0.0000 |
| 361264 | RMSE | 28.6767 | linear | 28.6767 | 0.0000 |
| 361616 | RMSE | 20.7741 | linear | 20.7741 | 0.0000 |
| 361622 | RMSE | 3110.8706 | Extra Trees | 2299.3100 | 0.1145 |

The conservative selector retained the baseline on six tasks. Connect-4 and Cars improved, while
ISOLET and three regression tasks produced important negative results. Therefore this protocol does
not satisfy the release requirement that median normalized performance improve over the fixed
no-search baseline. The gate is not lowered and locked tasks were not opened.

Each `tasks/task-*.json` contains paired-bootstrap decisions and complete fold outcomes. The
`workspaces/` tree contains typed specifications, environment and dataset provenance, fold results,
state, run manifests, and study summaries. Local Optuna SQLite databases are excluded because they
contain machine-local state; the portable study summaries preserve every trial, parameter set,
state, score, experiment ID, and workspace reference.
