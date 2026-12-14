import pandas as pd
import pytest

from experimentforge.data.loader import LoadedTask, OfficialSplit
from experimentforge.data.openml import ManifestEntry
from experimentforge.domain.models import TaskType
from experimentforge.research.baselines import run_baseline


def manifest(task_type: TaskType) -> ManifestEntry:
    regression = task_type == TaskType.REGRESSION
    return ManifestEntry(
        suite="OpenML-CTR23" if regression else "OpenML-CC18",
        suite_id=353 if regression else 99,
        task_id=1,
        task_type=task_type,
        dataset_id=2,
        dataset_name="synthetic-fixture",
        dataset_version=1,
        target="target",
        license="Public",
        source_url="https://openml.org/data/2",
        source_md5=None,
        source_sha256="a" * 64,
        split_url="https://openml.org/split/1",
        split_sha256="b" * 64,
        rows=20,
        features=3,
        cached_total_columns=3,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=1,
        classes=None if regression else 2,
        selection_rank=1,
    )


def task(task_type: TaskType) -> LoadedTask:
    features = pd.DataFrame(
        {
            "number": list(range(20)),
            "category": ["a", "b"] * 10,
        }
    )
    if task_type == TaskType.REGRESSION:
        target = pd.Series([float(value * 2 + 1) for value in range(20)])
    else:
        target = pd.Series(["negative", "positive"] * 10)
    splits = (
        OfficialSplit(0, 0, tuple(range(16)), tuple(range(16, 20))),
        OfficialSplit(0, 1, tuple(range(4, 20)), tuple(range(4))),
    )
    return LoadedTask(manifest(task_type), features, target, splits)


@pytest.mark.parametrize("family", ["dummy", "linear"])
def test_binary_baselines_use_roc_auc(family: str) -> None:
    result = run_baseline(task(TaskType.BINARY), family, max_splits=1)  # type: ignore[arg-type]
    assert result.metric == "roc_auc"
    assert result.higher_is_better is True
    assert len(result.fold_results) == 1
    assert 0 <= result.mean_score <= 1


@pytest.mark.parametrize("family", ["dummy", "linear"])
def test_regression_baselines_use_rmse(family: str) -> None:
    result = run_baseline(task(TaskType.REGRESSION), family, max_splits=2)  # type: ignore[arg-type]
    assert result.metric == "rmse"
    assert result.higher_is_better is False
    assert len(result.fold_results) == 2
    assert result.mean_score >= 0


def test_multiclass_baseline_uses_log_loss() -> None:
    loaded = task(TaskType.MULTICLASS)
    loaded = LoadedTask(
        manifest(TaskType.MULTICLASS),
        loaded.features,
        pd.Series(["a", "b", "c", "a"] * 5),
        loaded.splits,
    )
    result = run_baseline(loaded, "dummy", max_splits=1)
    assert result.metric == "log_loss"
    assert result.higher_is_better is False


def test_invalid_split_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        run_baseline(task(TaskType.BINARY), "dummy", max_splits=0)


@pytest.mark.parametrize(
    ("family", "parameters"),
    [
        ("random_forest", {"n_estimators": 10}),
        ("extra_trees", {"n_estimators": 10}),
        ("hist_gradient_boosting", {"max_iter": 10}),
    ],
)
def test_tree_and_boosting_models_execute_for_classification(
    family: str, parameters: dict[str, int]
) -> None:
    result = run_baseline(  # type: ignore[arg-type]
        task(TaskType.BINARY), family, max_splits=1, parameters=parameters
    )
    assert result.metric == "roc_auc"
    assert 0 <= result.mean_score <= 1


@pytest.mark.parametrize("family", ["random_forest", "extra_trees", "hist_gradient_boosting"])
def test_tree_and_boosting_models_execute_for_regression(family: str) -> None:
    parameters = {"n_estimators": 10} if family != "hist_gradient_boosting" else {"max_iter": 10}
    result = run_baseline(  # type: ignore[arg-type]
        task(TaskType.REGRESSION), family, max_splits=1, parameters=parameters
    )
    assert result.metric == "rmse"
    assert result.mean_score >= 0


def test_typed_preprocessing_choices_are_executable() -> None:
    loaded = task(TaskType.BINARY)
    features = loaded.features.copy()
    features.loc[0, "number"] = None
    features.loc[1, "category"] = None
    features.loc[16, "category"] = "unseen"
    configured = LoadedTask(loaded.entry, features, loaded.target, loaded.splits)
    result = run_baseline(
        configured,
        "linear",
        max_splits=1,
        numeric_imputer="mean",
        categorical_imputer="constant",
        categorical_encoder="ordinal",
        scale_numeric=True,
    )
    assert result.metric == "roc_auc"
