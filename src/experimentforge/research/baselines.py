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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from experimentforge.data.loader import LoadedTask, OfficialSplit
from experimentforge.domain.models import TaskType

ModelFamily = Literal["dummy", "linear"]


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


def _preprocessor(features: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric = list(features.select_dtypes(include="number").columns)
    categorical = [column for column in features.columns if column not in numeric]
    numeric_steps: list[tuple[str, BaseEstimator]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0.3,
    )


def _model(task_type: TaskType, family: ModelFamily, seed: int) -> BaseEstimator:
    if task_type == TaskType.REGRESSION:
        return DummyRegressor(strategy="mean") if family == "dummy" else Ridge(alpha=1.0)
    if family == "dummy":
        return DummyClassifier(strategy="prior", random_state=seed)
    return LogisticRegression(max_iter=2_000, random_state=seed, solver="lbfgs")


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
) -> tuple[str, bool, FoldResult]:
    train_indices = list(split.train_indices)
    test_indices = list(split.test_indices)
    pipeline = Pipeline(
        [
            ("preprocessor", _preprocessor(task.features, scale_numeric=family == "linear")),
            ("model", _model(task.entry.task_type, family, seed)),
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
) -> BaselineResult:
    if max_splits is not None and max_splits < 1:
        raise ValueError("max_splits must be positive")
    target: np.ndarray
    if task.entry.task_type == TaskType.REGRESSION:
        target = pd.to_numeric(task.target, errors="raise").to_numpy(dtype=float)
    else:
        target = LabelEncoder().fit_transform(task.target.astype(str))
    chosen_splits = task.splits[:max_splits] if max_splits is not None else task.splits
    evaluated = [
        _evaluate_fold(task, target, split, family, seed + index)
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
