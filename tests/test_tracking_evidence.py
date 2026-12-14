from pathlib import Path

from experimentforge.evaluation.tracking import evaluate_operational_tracking
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.tracking.mlflow import MLflowTracker
from tests.test_execution_engine import loaded_task, specification


def test_tracking_evidence_cross_verifies_workspace_and_mlflow(tmp_path: Path) -> None:
    database_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    tracker = MLflowTracker(
        database_uri,
        "evidence-test",
        (tmp_path / "mlflow-artifacts").as_uri(),
    )
    workspace_root = tmp_path / "workspaces"
    ExperimentEngine(workspace_root, tracker).execute(
        specification("tracked", "linear"), loaded_task(), max_splits=1
    )
    report = evaluate_operational_tracking(
        workspace_root, database_uri, experiment_name="evidence-test"
    )
    assert report.passed
    assert report.workspace_runs == report.tracking_runs == 1
    assert report.finished_runs == report.matched_experiment_ids == 1
    assert report.matched_metrics == report.matched_model_families == 1
    assert report.zero_cost_runs == 1


def test_tracking_evidence_fails_closed_for_missing_experiment(tmp_path: Path) -> None:
    database_uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    report = evaluate_operational_tracking(
        tmp_path / "empty-workspaces", database_uri, experiment_name="missing"
    )
    assert not report.passed
    assert report.workspace_runs == report.tracking_runs == 0
