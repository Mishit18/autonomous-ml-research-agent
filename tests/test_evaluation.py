from __future__ import annotations

import json
from pathlib import Path

import pytest

from experimentforge.evaluation import EvaluationCategory, evaluate_suite, load_locked_suite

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
