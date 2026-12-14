# Development evidence

These artifacts prove the first end-to-end data path against pinned public tasks. They are
development evidence, not the final locked benchmark.

## Commands

```powershell
experimentforge profile-task 125920 --output reports/evidence/task-125920-profile.json
experimentforge run-baseline 125920 --family dummy --max-splits 1 --output reports/evidence/task-125920-dummy.json
experimentforge run-baseline 125920 --family linear --max-splits 1 --output reports/evidence/task-125920-linear.json
experimentforge profile-task 361235 --output reports/evidence/task-361235-profile.json
experimentforge run-baseline 361235 --family dummy --max-splits 1 --output reports/evidence/task-361235-dummy.json
experimentforge run-baseline 361235 --family linear --max-splits 1 --output reports/evidence/task-361235-linear.json
```

Task 125920 is binary classification. On its first official OpenML fold, the dummy baseline scores
0.5000 ROC-AUC and the linear pipeline scores 0.6223. Its profile also identifies conflicting
duplicate feature groups and duplicate feature vectors crossing two official partitions.

Task 361235 is regression. On its first official fold, the dummy baseline scores 7.4780 RMSE and the
linear pipeline scores 4.8697. Lower RMSE is better.

Timing fields are observational and may vary by machine. Scores are the reproducibility targets.

