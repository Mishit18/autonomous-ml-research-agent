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
It distinguishes one-fold smoke evidence from the three-fold comparison. The later multi-task
release evidence is published separately under
`reports/evidence/benchmarks/benchmark-v2/locked/`; the development card is intentionally retained
as a point-in-time artifact and is not silently rewritten after its cited evidence was frozen.
