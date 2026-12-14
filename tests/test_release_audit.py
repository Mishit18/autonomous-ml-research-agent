from pathlib import Path

from experimentforge.evaluation.release import audit_release_repository

REPOSITORY = Path(__file__).resolve().parents[1]


def test_release_audit_verifies_all_committed_local_evidence() -> None:
    report = audit_release_repository(REPOSITORY, expected_version="1.0.0")
    assert report.passed
    assert report.passed_gates == report.total_gates
    assert report.total_gates >= 13
    assert len(report.external_release_gates) == 3


def test_release_audit_rejects_wrong_package_version() -> None:
    report = audit_release_repository(REPOSITORY, expected_version="9.9.9")
    assert not report.passed
    version_gate = next(item for item in report.gates if item.name == "package_version")
    assert not version_gate.passed
