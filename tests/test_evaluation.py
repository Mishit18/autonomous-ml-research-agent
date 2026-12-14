from __future__ import annotations

import json
from pathlib import Path

import pytest

from experimentforge.evaluation import (
    EvaluationCategory,
    evaluate_contract_gates,
    evaluate_repair_ablation,
    evaluate_suite,
    load_locked_suite,
)

MANIFEST = Path("data/evaluation/manifest-v1.json")


def test_locked_suite_is_checksum_pinned_balanced_and_unique() -> None:
    manifest, cases = load_locked_suite(MANIFEST)
    assert manifest.case_count == 400
    assert len(cases) == 400
    assert len({case.case_id for case in cases}) == 400
    assert manifest.category_counts == {category: 40 for category in EvaluationCategory}


def test_locked_suite_executes_every_case_successfully() -> None:
    summary = evaluate_suite(MANIFEST)
    assert summary.total == 400
    assert summary.cases_sha256 == (
        "5b8311e2c8de20c21b677e52a2a0a12a021b61be7f8c3b1650fbed4116329d0b"
    )
    assert summary.passed == 400
    assert summary.accuracy == 1.0
    assert summary.category_accuracy == {category: 1.0 for category in EvaluationCategory}


def test_locked_suite_rejects_checksum_drift(tmp_path: Path) -> None:
    source_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    source_cases = MANIFEST.parent / source_manifest["cases_path"]
    cases = tmp_path / "locked-v1.jsonl"
    cases.write_bytes(source_cases.read_bytes() + b"\n")
    manifest = tmp_path / "manifest-v1.json"
    manifest.write_text(json.dumps(source_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_locked_suite(manifest)


def test_repair_ablation_beats_planner_only_without_nonrepairable_harm() -> None:
    summary = evaluate_repair_ablation(MANIFEST, bootstrap_samples=2_000, seed=42)
    assert len(summary.cases) == 40
    assert summary.full_agent_success_rate == 0.85
    assert summary.planner_only_success_rate == 0.35
    assert summary.absolute_success_lift == 0.5
    assert summary.confidence_low > 0
    assert summary.confidence_high >= summary.absolute_success_lift
    assert summary.repairable_fault_cases == 20
    assert summary.repair_success_rate == 1.0
    assert summary.nonrepairable_cases == 10
    assert summary.nonrepairable_harm_count == 0
    assert summary.beats_planner_only


def test_repair_ablation_validates_bootstrap_budget() -> None:
    with pytest.raises(ValueError, match="between 1000 and 100000"):
        evaluate_repair_ablation(MANIFEST, bootstrap_samples=999)


def test_contract_gate_summary_measures_named_metrics_without_scope_inflation() -> None:
    summary = evaluate_contract_gates(MANIFEST)
    assert summary.diagnosis_macro_f1 == 1.0
    assert summary.leakage_recall == 1.0
    assert summary.valid_plan_acceptance == 1.0
    assert summary.invalid_plan_rejection == 1.0
    assert summary.repair_success == 1.0
    assert summary.controlled_champion_selection == 1.0
    assert summary.report_citation_precision == 1.0
    assert summary.checkpoint_recovery == 1.0
    assert summary.unauthorized_action_count == 0
    assert summary.budget_overrun_count == 0
    assert summary.covered_gates_pass
    assert len(summary.excluded_release_gates) == 3
