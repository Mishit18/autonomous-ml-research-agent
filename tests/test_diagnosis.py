import pytest

from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType
from experimentforge.research.diagnosis import (
    FailureCategory,
    FailureEvidence,
    diagnose_failure,
    repair_specification,
)


@pytest.mark.parametrize(
    ("evidence", "category", "repairable"),
    [
        (
            FailureEvidence(error_type="TimeoutExpired", message="timed out"),
            FailureCategory.TIMEOUT,
            True,
        ),
        (
            FailureEvidence(error_type="Worker", message="stopped", exit_code=124),
            FailureCategory.TIMEOUT,
            True,
        ),
        (
            FailureEvidence(error_type="MemoryError", message="out of memory"),
            FailureCategory.MEMORY,
            True,
        ),
        (
            FailureEvidence(error_type="Worker", message="killed", exit_code=137),
            FailureCategory.MEMORY,
            True,
        ),
        (
            FailureEvidence(error_type="ConvergenceWarning", message="failed to converge"),
            FailureCategory.CONVERGENCE,
            True,
        ),
        (
            FailureEvidence(error_type="ValueError", message="input contains NaN"),
            FailureCategory.NUMERICAL,
            True,
        ),
        (
            FailureEvidence(error_type="DatasetLoadError", message="checksum mismatch"),
            FailureCategory.DATA_CONTRACT,
            False,
        ),
        (
            FailureEvidence(error_type="PolicyError", message="unauthorized tool"),
            FailureCategory.POLICY,
            False,
        ),
        (
            FailureEvidence(error_type="RuntimeError", message="unexpected failure"),
            FailureCategory.UNKNOWN,
            False,
        ),
    ],
)
def test_diagnosis_taxonomy(
    evidence: FailureEvidence, category: FailureCategory, repairable: bool
) -> None:
    diagnosis = diagnose_failure(evidence)
    assert diagnosis.category == category
    assert diagnosis.repairable is repairable


def spec(family: str, parameters: dict[str, int | float]) -> ExperimentSpec:
    return ExperimentSpec(
        dataset=DatasetRef(
            suite="OpenML-CTR23",
            task_id=7,
            dataset_id=17,
            dataset_version=1,
            target="target",
            task_type=TaskType.REGRESSION,
            sha256="a" * 64,
        ),
        primary_metric="rmse",
        model_family=family,  # type: ignore[arg-type]
        model_parameters=parameters,
        workspace="campaign/run",
    )


def test_complexity_repair_only_reduces_allowlisted_parameters() -> None:
    original = spec(
        "random_forest",
        {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 1, "max_features": 1.0},
    )
    diagnosis = diagnose_failure(FailureEvidence(error_type="MemoryError", message="OOM"))
    repaired = repair_specification(original, diagnosis)
    assert repaired.model_parameters["n_estimators"] == 100
    assert repaired.model_parameters["max_depth"] == 20
    assert repaired.scale_numeric
    assert original.model_parameters["n_estimators"] == 200


def test_numerical_repair_strengthens_linear_regularization() -> None:
    original = spec("linear", {"regularization": 2.0, "max_iter": 2_000})
    diagnosis = diagnose_failure(
        FailureEvidence(error_type="ConvergenceWarning", message="failed to converge")
    )
    repaired = repair_specification(original, diagnosis)
    assert repaired.model_parameters["regularization"] == 20.0
    assert repaired.scale_numeric


@pytest.mark.parametrize(
    "message", ["checksum mismatch", "unauthorized process", "unexpected failure"]
)
def test_nonrepairable_failures_never_modify_specification(message: str) -> None:
    original = spec("linear", {"regularization": 1.0, "max_iter": 2_000})
    diagnosis = diagnose_failure(FailureEvidence(error_type="RuntimeError", message=message))
    assert not diagnosis.repairable
    assert repair_specification(original, diagnosis) is original
