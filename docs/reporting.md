# Evidence-backed reporting

Research reports and model cards are typed documents whose claims reference immutable artifacts.
Each citation contains a stable ID, workspace-relative path, description, and SHA-256 digest. Each
claim must cite at least one known citation, and report sections may include only known claims.

Before rendering, `EvidenceStore` resolves every path beneath one configured root and recomputes
its digest. Missing files, path traversal, changed bytes, unknown references, and duplicate IDs fail
closed. Rendering produces both machine-readable `report.json` and human-readable `report.md`;
existing bundle directories are never overwritten.

Use:

```powershell
experimentforge export-report report-spec.json reports/evidence reports/generated/model-card
```

The committed Airfoil development card under `reports/evidence/reports/airfoil-model-card/` cites
the pinned profile, isolated baseline, bounded optimization summary, and paired bootstrap result.
It also distinguishes one-fold smoke evidence from the three-fold comparison and explicitly states
that the final locked 24-task benchmark is still pending.
