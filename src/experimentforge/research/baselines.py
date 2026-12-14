"""Deterministic, preprocessing-safe baseline evaluation on official splits."""

from __future__ import annotations

import time
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

from experimentforge.data.loader import LoadedTask, OfficialSplit
from experimentforge.domain.models import TaskType

ModelFamily = Literal[
    "dummy", "linear", "random_forest", "extra_trees", "hist_gradient_boosting", "mlp"
]
ParameterValue = int | float | str | bool | None


def _parameter(
    parameters: dict[str, ParameterValue], key: str, default: int | float
) -> int | float | str | bool:
    value = parameters.get(key, default)
    return default if value is None else value


@dataclass(frozen=True)
class FoldResult:
    repeat: int
    fold: int
    score: float
    fit_seconds: float
    predict_seconds: float
    train_rows: int
    test_rows: int


@dataclass(frozen=True)
class BaselineResult:
    task_id: int
    model_family: ModelFamily
    metric: str
    higher_is_better: bool
    fold_results: tuple[FoldResult, ...]
    mean_score: float
    std_score: float


def _preprocessor(
    features: pd.DataFrame,
    family: ModelFamily,
    *,
    numeric_imputer: Literal["mean", "median"],
    categorical_imputer: Literal["most_frequent", "constant"],
    categorical_encoder: Literal["one_hot", "ordinal"],
    scale_numeric: bool,
) -> ColumnTransformer:
    numeric = list(features.select_dtypes(include="number").columns)
    categorical = [column for column in features.columns if column not in numeric]
    numeric_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy=numeric_imputer))
    ]
    if scale_numeric or family in {"linear", "mlp"}:
        numeric_steps.append(("scaler", StandardScaler()))
    dense_histogram = family in {"hist_gradient_boosting", "mlp"}
    encoder: BaseEstimator
    if categorical_encoder == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=not dense_histogram,
        )
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy=categorical_imputer,
                                fill_value="<MISSING>",
                            ),
                        ),
                        ("encoder", encoder),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0.0 if dense_histogram else 0.3,
    )


def _model(
    task_type: TaskType,
    family: ModelFamily,
    seed: int,
    parameters: dict[str, ParameterValue],
    use_gpu: bool = False,
) -> BaseEstimator:
    regression = task_type == TaskType.REGRESSION
    if task_type == TaskType.REGRESSION:
        if family == "dummy":
            return DummyRegressor(strategy="mean")
        if family == "linear":
            return Ridge(alpha=float(_parameter(parameters, "regularization", 1.0)))
    elif family == "dummy":
        return DummyClassifier(strategy="prior", random_state=seed)
    elif family == "linear":
        return LogisticRegression(
            C=1 / float(_parameter(parameters, "regularization", 1.0)),
            max_iter=int(_parameter(parameters, "max_iter", 2_000)),
            random_state=seed,
            solver="lbfgs",
        )
    if family in {"random_forest", "extra_trees"}:
        forest_arguments = {
            "n_estimators": int(_parameter(parameters, "n_estimators", 200)),
            "max_depth": parameters.get("max_depth"),
            "min_samples_leaf": int(_parameter(parameters, "min_samples_leaf", 1)),
            "max_features": float(_parameter(parameters, "max_features", 1.0)),
            "n_jobs": 1,
            "random_state": seed,
        }
        if family == "random_forest":
            return (
                RandomForestRegressor(**forest_arguments)
                if regression
                else RandomForestClassifier(**forest_arguments)
            )
        return (
            ExtraTreesRegressor(**forest_arguments)
            if regression
            else ExtraTreesClassifier(**forest_arguments)
        )
    if family == "hist_gradient_boosting":
        histogram_arguments = {
            "learning_rate": float(_parameter(parameters, "learning_rate", 0.1)),
            "max_iter": int(_parameter(parameters, "max_iter", 200)),
            "max_leaf_nodes": int(_parameter(parameters, "max_leaf_nodes", 31)),
            "l2_regularization": float(_parameter(parameters, "l2_regularization", 0.0)),
            "random_state": seed,
        }
        return (
            HistGradientBoostingRegressor(**histogram_arguments)
            if regression
            else HistGradientBoostingClassifier(**histogram_arguments)
        )
    if family == "mlp":
        from experimentforge.research.mlp import BoundedTorchMLP

        return BoundedTorchMLP(
            task_type=task_type,
            hidden_width=int(_parameter(parameters, "hidden_width", 128)),
            hidden_layers=int(_parameter(parameters, "hidden_layers", 2)),
            dropout=float(_parameter(parameters, "dropout", 0.1)),
            learning_rate=float(_parameter(parameters, "learning_rate", 0.001)),
            max_epochs=int(_parameter(parameters, "max_epochs", 100)),
            batch_size=int(_parameter(parameters, "batch_size", 256)),
            weight_decay=float(_parameter(parameters, "weight_decay", 0.0001)),
            patience=int(_parameter(parameters, "patience", 10)),
            seed=seed,
            use_gpu=use_gpu,
        )
    raise ValueError(f"unsupported model family: {family}")


def _classification_score(
    task_type: TaskType, y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[str, bool, float]:
    if task_type == TaskType.BINARY:
        return "roc_auc", True, float(roc_auc_score(y_true, probabilities[:, 1]))
    return (
        "log_loss",
        False,
        float(log_loss(y_true, probabilities, labels=np.arange(probabilities.shape[1]))),
    )


def _evaluate_fold(
    task: LoadedTask,
    target: np.ndarray,
    split: OfficialSplit,
    family: ModelFamily,
    seed: int,
    parameters: dict[str, ParameterValue],
    use_gpu: bool,
    numeric_imputer: Literal["mean", "median"],
    categorical_imputer: Literal["most_frequent", "constant"],
    categorical_encoder: Literal["one_hot", "ordinal"],
    scale_numeric: bool,
) -> tuple[str, bool, FoldResult]:
    train_indices = list(split.train_indices)
    test_indices = list(split.test_indices)
    pipeline = Pipeline(
        [
            (
                "preprocessor",
                _preprocessor(
                    task.features,
                    family,
                    numeric_imputer=numeric_imputer,
                    categorical_imputer=categorical_imputer,
                    categorical_encoder=categorical_encoder,
                    scale_numeric=scale_numeric,
                ),
            ),
            ("model", _model(task.entry.task_type, family, seed, parameters, use_gpu)),
        ]
    )
    started = time.perf_counter()
    pipeline.fit(task.features.iloc[train_indices], target[train_indices])
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if task.entry.task_type == TaskType.REGRESSION:
        predictions = pipeline.predict(task.features.iloc[test_indices])
        metric, higher, score = (
            "rmse",
            False,
            float(mean_squared_error(target[test_indices], predictions) ** 0.5),
        )
    else:
        probabilities = pipeline.predict_proba(task.features.iloc[test_indices])
        metric, higher, score = _classification_score(
            task.entry.task_type, target[test_indices], probabilities
        )
    predict_seconds = time.perf_counter() - started
    return (
        metric,
        higher,
        FoldResult(
            repeat=split.repeat,
            fold=split.fold,
            score=score,
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            train_rows=len(train_indices),
            test_rows=len(test_indices),
        ),
    )


def run_baseline(
    task: LoadedTask,
    family: ModelFamily,
    *,
    seed: int = 42,
    max_splits: int | None = None,
    parameters: dict[str, ParameterValue] | None = None,
    use_gpu: bool = False,
    numeric_imputer: Literal["mean", "median"] = "median",
    categorical_imputer: Literal["most_frequent", "constant"] = "most_frequent",
    categorical_encoder: Literal["one_hot", "ordinal"] = "one_hot",
    scale_numeric: bool = False,
) -> BaselineResult:
    if max_splits is not None and max_splits < 1:
        raise ValueError("max_splits must be positive")
    target: np.ndarray
    if task.entry.task_type == TaskType.REGRESSION:
        target = pd.to_numeric(task.target, errors="raise").to_numpy(dtype=float)
    else:
        target = LabelEncoder().fit_transform(task.target.astype(str))
    chosen_splits = task.splits[:max_splits] if max_splits is not None else task.splits
    normalized_parameters = parameters or {}
    evaluated = [
        _evaluate_fold(
            task,
            target,
            split,
            family,
            seed + index,
            normalized_parameters,
            use_gpu,
            numeric_imputer,
            categorical_imputer,
            categorical_encoder,
            scale_numeric,
        )
        for index, split in enumerate(chosen_splits)
    ]
    metrics = {item[0] for item in evaluated}
    directions = {item[1] for item in evaluated}
    if len(metrics) != 1 or len(directions) != 1:
        raise RuntimeError("fold evaluation produced inconsistent metrics")
    fold_results = tuple(item[2] for item in evaluated)
    scores = [result.score for result in fold_results]
    return BaselineResult(
        task_id=task.entry.task_id,
        model_family=family,
        metric=metrics.pop(),
        higher_is_better=directions.pop(),
        fold_results=fold_results,
        mean_score=mean(scores),
        std_score=pstdev(scores),
    )
