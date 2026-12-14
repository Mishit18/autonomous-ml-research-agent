# Benchmark-v2 development result

This directory is the complete public result of the frozen `benchmark-v2` development protocol on
the eight manifest-v2 development tasks. It is development evidence, not locked-test evidence.

```text
Protocol SHA-256: 9d6ba9b2d0fb9fd7e24bee2d982b3fda201134e896821ce3cfc693096af79c0b
Tasks requested/completed: 8/8
Task failures: 0
Hosted inference cost: USD 0
Median normalized improvement: 0.0022815529
Bootstrap 95% CI: [0.0, 0.7756325389]
Improved task fraction: 0.50
Elapsed time reported by the resumable runner: 176.6689 seconds
```

| Task | Metric | Fixed linear | Selected champion | Champion score | Normalized gain |
| ---: | --- | ---: | --- | ---: | ---: |
| 15 | ROC-AUC | 0.9946 | linear | 0.9946 | 0.0000 |
| 3481 | log-loss | 0.1440 | optimized linear | 0.1298 | 0.0046 |
| 125920 | ROC-AUC | 0.6492 | linear | 0.6492 | 0.0000 |
| 146195 | log-loss | 0.5969 | histogram gradient boosting | 0.3808 | 0.8728 |
| 361253 | RMSE | 13.1456 | linear | 13.1456 | 0.0000 |
| 361264 | RMSE | 28.6767 | optimized linear | 26.8376 | 0.7756 |
| 361616 | RMSE | 20.7741 | linear | 20.7741 | 0.0000 |
| 361622 | RMSE | 3110.8706 | Extra Trees | 2299.3100 | 0.1145 |

The conservative selector promoted four challengers and retained the fixed baseline on four tasks.
Adding bounded linear regularization search changed the development median from `0.0` in
`benchmark-v1` to a positive `0.0022815529`. The task-level bootstrap interval still includes zero,
so this result supports the protocol revision but is not evidence of population-level statistical
significance. The release claim depends on the untouched locked tasks and is not made here.

Each `tasks/task-*.json` contains paired-bootstrap decisions and complete fold outcomes. The
`workspaces/` tree contains typed specifications, environment and dataset provenance, fold results,
state, run manifests, and portable study summaries. Machine-local Optuna SQLite databases remain
excluded. The interrupted execution was resumed from persisted studies; completed trials were not
rerun and no family exceeded its four-trial budget.
