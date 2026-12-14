import pytest
from pydantic import ValidationError

from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType


def dataset(task_type: TaskType = TaskType.BINARY) -> DatasetRef:
    return DatasetRef(
        suite="OpenML-CTR23" if task_type == TaskType.REGRESSION else "OpenML-CC18",
        task_id=1,
        dataset_id=2,
        dataset_version=1,
        target="label",
        task_type=task_type,
        sha256="a" * 64,
    )


def test_valid_classification_spec() -> None:
    spec = ExperimentSpec(
        dataset=dataset(),
        primary_metric="roc_auc",
        model_family="linear",
        workspace="campaign/run-1",
    )
    assert spec.seed == 42


@pytest.mark.parametrize("workspace", ["../escape", "/absolute", "a/../../escape"])
def test_workspace_escape_is_rejected(workspace: str) -> None:
    with pytest.raises(ValidationError):
        ExperimentSpec(
            dataset=dataset(),
            primary_metric="roc_auc",
            model_family="linear",
            workspace=workspace,
        )


def test_metric_must_match_task_type() -> None:
    with pytest.raises(ValidationError, match="classification metric"):
        ExperimentSpec(
            dataset=dataset(TaskType.REGRESSION),
            primary_metric="accuracy",
            model_family="linear",
            workspace="campaign/run",
        )


def test_regression_metric_is_rejected_for_classification() -> None:
    with pytest.raises(ValidationError, match="regression metric"):
        ExperimentSpec(
            dataset=dataset(),
            primary_metric="rmse",
            model_family="linear",
            workspace="campaign/run",
        )


def test_suite_must_match_task_type() -> None:
    with pytest.raises(ValidationError, match="classification tasks"):
        DatasetRef(
            suite="OpenML-CC18",
            task_id=1,
            dataset_id=2,
            dataset_version=1,
            target="label",
            task_type=TaskType.REGRESSION,
            sha256="a" * 64,
        )
    with pytest.raises(ValidationError, match="regression tasks"):
        DatasetRef(
            suite="OpenML-CTR23",
            task_id=1,
            dataset_id=2,
            dataset_version=1,
            target="label",
            task_type=TaskType.BINARY,
            sha256="a" * 64,
        )


def test_gpu_is_restricted_to_mlp() -> None:
    with pytest.raises(ValidationError, match="GPU use only"):
        ExperimentSpec(
            dataset=dataset(),
            primary_metric="accuracy",
            model_family="random_forest",
            workspace="campaign/run",
            use_gpu=True,
        )


def test_model_parameters_are_normalized_and_bounded() -> None:
    spec = ExperimentSpec(
        dataset=dataset(),
        primary_metric="roc_auc",
        model_family="random_forest",
        model_parameters={"n_estimators": 10, "max_depth": 3},
        workspace="campaign/run",
    )
    assert spec.model_parameters["n_estimators"] == 10
    assert spec.model_parameters["min_samples_leaf"] == 1
    with pytest.raises(ValidationError):
        ExperimentSpec(
            dataset=dataset(),
            primary_metric="roc_auc",
            model_family="random_forest",
            model_parameters={"n_estimators": 1},
            workspace="campaign/run",
        )
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ExperimentSpec(
            dataset=dataset(),
            primary_metric="roc_auc",
            model_family="linear",
            model_parameters={"arbitrary_code": "no"},
            workspace="campaign/run",
        )
