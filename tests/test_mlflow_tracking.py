from pathlib import Path

import pytest

from experimentforge.execution.engine import ExperimentEngine
from experimentforge.tracking.mlflow import MLflowTracker
from tests.test_execution_engine import loaded_task, specification


def test_mlflow_tracker_records_metrics_parameters_and_artifacts(tmp_path: Path) -> None:
    artifacts = tmp_path / "mlflow-artifacts"
    artifacts.mkdir()
    database_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    tracker = MLflowTracker(database_uri, "test-experiment", artifacts.as_uri())
    parent_run_id = tracker.start_parent("study", {"purpose": "test"})
    spec = specification("tracked")
    record = ExperimentEngine(tmp_path / "workspaces", tracker).execute(
        spec, loaded_task(), parent_run_id=parent_run_id
    )
    tracker.finish_parent(parent_run_id, "FINISHED", {"best_score": record.mean_score})
    assert record.tracking_run_id is not None
    run = tracker.client.get_run(record.tracking_run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["model_family"] == "random_forest"
    assert run.data.metrics["mean_score"] == record.mean_score
    assert run.data.metrics["hosted_cost_usd"] == 0.0
    assert run.data.tags["mlflow.parentRunId"] == parent_run_id
    parent = tracker.client.get_run(parent_run_id)
    assert parent.info.status == "FINISHED"
    assert parent.data.metrics["best_score"] == record.mean_score
    artifact_names = {
        artifact.path for artifact in tracker.client.list_artifacts(record.tracking_run_id)
    }
    assert {"spec.json", "result.json", "state.json"}.issubset(artifact_names)
    repeated_run_id = tracker.log_completed(
        spec, record, tmp_path / "workspaces/tracked", parent_run_id
    )
    assert repeated_run_id == record.tracking_run_id
    assert len(tracker.client.search_runs([tracker.experiment_id])) == 2
    second = MLflowTracker(database_uri, "test-experiment", artifacts.as_uri())
    assert second.experiment_id == tracker.experiment_id


def test_mlflow_tracker_records_failed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = tmp_path / "mlflow-artifacts"
    artifacts.mkdir()
    database_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    tracker = MLflowTracker(database_uri, "failed-experiment", artifacts.as_uri())

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("expected tracked failure")

    monkeypatch.setattr("experimentforge.execution.engine.run_baseline", fail)
    with pytest.raises(RuntimeError, match="expected tracked failure"):
        ExperimentEngine(tmp_path / "workspaces", tracker).execute(
            specification("failed"), loaded_task()
        )
    runs = tracker.client.search_runs([tracker.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert runs[0].data.tags["experimentforge.error_type"] == "RuntimeError"
    assert runs[0].data.metrics["hosted_cost_usd"] == 0.0
