from __future__ import annotations

from pathlib import Path

from experimentforge.evaluation.operations import build_operational_metrics_report
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import WorkerOutcome
from tests.test_execution_engine import loaded_task, specification


def test_operational_report_verifies_artifacts_latency_utilization_and_cost(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspaces"
    ExperimentEngine(workspace_root).execute(
        specification("measured", "linear"), loaded_task(), max_splits=1
    )
    outcome_path = tmp_path / "outcome.json"
    outcome_path.write_text(
        WorkerOutcome(
            container_name="measured-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
            elapsed_seconds=2.5,
            utilization_samples=3,
            max_cpu_percent=150.0,
            peak_memory_bytes=100 * 1024**2,
        ).model_dump_json(),
        encoding="utf-8",
    )
    report = build_operational_metrics_report(
        workspace_root,
        "measured",
        outcome_path,
    )
    assert report.passed
    assert report.artifact_hashes_verified
    assert report.fold_count == 1
    assert report.utilization_samples == 3
    assert report.hosted_cost_usd == 0
    assert report.peak_memory_fraction < 1


def test_operational_report_fails_when_a_resource_ceiling_is_exceeded(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspaces"
    ExperimentEngine(workspace_root).execute(
        specification("over-limit", "linear"), loaded_task(), max_splits=1
    )
    outcome_path = tmp_path / "outcome.json"
    outcome_path.write_text(
        WorkerOutcome(
            container_name="over-limit-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
            elapsed_seconds=2.5,
            utilization_samples=1,
            max_cpu_percent=10_000.0,
            peak_memory_bytes=100 * 1024**2,
        ).model_dump_json(),
        encoding="utf-8",
    )
    report = build_operational_metrics_report(
        workspace_root,
        "over-limit",
        outcome_path,
    )
    assert not report.resource_ceilings_respected
    assert not report.passed
