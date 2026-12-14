from pathlib import Path

import pandas as pd
import pytest

from experimentforge.data.loader import LoadedTask, OfficialSplit
from experimentforge.data.openml import ManifestEntry
from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType
from experimentforge.execution.engine import ExecutionPolicyError, ExperimentEngine


def loaded_task() -> LoadedTask:
    entry = ManifestEntry(
        suite="OpenML-CC18",
        suite_id=99,
        task_id=7,
        task_type=TaskType.BINARY,
        dataset_id=17,
        dataset_name="tiny",
        dataset_version=1,
        target="class",
        license="Public",
        source_url="https://openml.org/data/17",
        source_sha256="a" * 64,
        split_url="https://openml.org/split/7",
        split_sha256="b" * 64,
        rows=20,
        features=3,
        cached_total_columns=3,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=1,
        classes=2,
        selection_rank=1,
    )
    features = pd.DataFrame({"x": range(20), "kind": ["a", "b"] * 10})
    target = pd.Series(["no", "yes"] * 10)
    split = OfficialSplit(0, 0, tuple(range(16)), tuple(range(16, 20)))
    return LoadedTask(entry, features, target, (split,))


def specification(workspace: str, family: str = "random_forest") -> ExperimentSpec:
    task = loaded_task().entry
    return ExperimentSpec(
        dataset=DatasetRef(
            suite="OpenML-CC18",
            task_id=task.task_id,
            dataset_id=task.dataset_id,
            dataset_version=task.dataset_version,
            target=task.target,
            task_type=task.task_type,
            sha256=task.source_sha256,
        ),
        primary_metric="roc_auc",
        model_family=family,
        model_parameters={"n_estimators": 10} if family == "random_forest" else {},
        workspace=workspace,
    )


def test_engine_writes_hashed_replay_artifacts(tmp_path: Path) -> None:
    engine = ExperimentEngine(tmp_path)
    task = loaded_task()
    first = engine.execute(specification("first"), task)
    replay = engine.replay("first", "replay", task, max_splits=1)
    assert first.status == "completed"
    assert replay.agreement is True
    assert replay.max_absolute_delta == 0.0
    assert replay.fold_count == 1
    assert replay.replay_experiment_id != replay.source_experiment_id
    assert (tmp_path / "replay" / "replay.json").is_file()
    assert (tmp_path / "first" / "run.json").is_file()
    assert engine.verify_workspace("first") == first
    assert {artifact.path for artifact in first.artifacts} == {
        "spec.json",
        "provenance.json",
        "result.json",
        "state.json",
    }


def test_engine_rejects_reused_workspace_and_dataset_mismatch(tmp_path: Path) -> None:
    engine = ExperimentEngine(tmp_path)
    task = loaded_task()
    spec = specification("run")
    engine.execute(spec, task)
    with pytest.raises(ExecutionPolicyError, match="already contains"):
        engine.execute(spec, task)
    bad = spec.model_copy(
        update={"dataset": spec.dataset.model_copy(update={"sha256": "f" * 64}), "workspace": "bad"}
    )
    with pytest.raises(ExecutionPolicyError, match="sha256"):
        engine.execute(bad, task)


def test_replay_rejects_tampered_source_artifact(tmp_path: Path) -> None:
    engine = ExperimentEngine(tmp_path)
    task = loaded_task()
    engine.execute(specification("source"), task, max_splits=1)
    (tmp_path / "source" / "result.json").write_text('{"tampered":true}\n')
    with pytest.raises(ExecutionPolicyError, match="digest mismatch"):
        engine.replay("source", "replay", task, max_splits=1)


def test_engine_executes_bounded_mlp(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    spec = specification("mlp", "mlp").model_copy(
        update={
            "model_parameters": {
                "hidden_width": 8,
                "hidden_layers": 1,
                "max_epochs": 2,
                "batch_size": 8,
                "patience": 1,
            }
        }
    )
    result = ExperimentEngine(tmp_path).execute(spec, loaded_task())
    assert result.status == "completed"
    assert result.model_family == "mlp"


def test_engine_persists_failure_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("controlled failure")

    monkeypatch.setattr("experimentforge.execution.engine.run_baseline", fail)
    with pytest.raises(RuntimeError, match="controlled failure"):
        ExperimentEngine(tmp_path).execute(specification("failed"), loaded_task())
    assert '"status":"failed"' in (tmp_path / "failed" / "state.json").read_text()
    assert "controlled failure" in (tmp_path / "failed" / "failure.json").read_text()
