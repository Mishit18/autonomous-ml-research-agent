"""Evidence-producing tabular profiling and leakage diagnostics."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

from experimentforge.domain.models import TaskType


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class FindingKind(StrEnum):
    TARGET_COPY = "target_copy"
    SUSPICIOUS_NAME = "suspicious_name"
    IDENTIFIER = "identifier"
    DUPLICATE_CONFLICT = "duplicate_conflict"
    SPLIT_OVERLAP = "split_overlap"


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: FindingKind
    severity: Severity
    column: str | None
    evidence: dict[str, Any]


class DataProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    features: int
    numeric_features: int
    categorical_features: int
    missing_cells: int
    missing_percent: float
    duplicate_rows: int
    duplicate_feature_rows: int
    constant_features: tuple[str, ...]
    high_cardinality_features: tuple[str, ...]
    target_missing: int
    target_unique: int
    target_distribution: dict[str, int]
    target_summary: dict[str, float]
    findings: tuple[Finding, ...]


def _normalized(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("<MISSING>").str.strip().str.casefold()


def profile_data(
    features: pd.DataFrame, target: pd.Series, task_type: TaskType | None = None
) -> DataProfile:
    if len(features) != len(target):
        raise ValueError("features and target must have identical row counts")
    numeric = tuple(features.select_dtypes(include="number").columns.astype(str))
    categorical = tuple(column for column in features.columns.astype(str) if column not in numeric)
    missing_cells = int(features.isna().sum().sum())
    total_cells = max(features.shape[0] * features.shape[1], 1)
    constant = tuple(
        str(column) for column in features.columns if features[column].nunique(dropna=False) <= 1
    )
    high_cardinality = tuple(
        str(column)
        for column in features.columns
        if features[column].nunique(dropna=True) > max(100, int(len(features) * 0.5))
    )
    findings: list[Finding] = []
    normalized_target = _normalized(target)
    for column in features.columns:
        if _normalized(features[column]).equals(normalized_target):
            findings.append(
                Finding(
                    kind=FindingKind.TARGET_COPY,
                    severity=Severity.CRITICAL,
                    column=str(column),
                    evidence={"matching_rows": len(features)},
                )
            )
        lowered = str(column).casefold()
        if any(token in lowered for token in ("target", "label", "outcome")):
            findings.append(
                Finding(
                    kind=FindingKind.SUSPICIOUS_NAME,
                    severity=Severity.WARNING,
                    column=str(column),
                    evidence={"name": str(column)},
                )
            )
        if features[column].nunique(dropna=True) == len(features) and len(features) > 1:
            findings.append(
                Finding(
                    kind=FindingKind.IDENTIFIER,
                    severity=Severity.WARNING,
                    column=str(column),
                    evidence={"unique_ratio": 1.0},
                )
            )
    combined = features.copy()
    combined["__target__"] = target.to_numpy()
    conflicting = (
        int(
            combined.groupby(list(features.columns), dropna=False)["__target__"]
            .nunique()
            .gt(1)
            .sum()
        )
        if len(features.columns)
        else 0
    )
    if conflicting:
        findings.append(
            Finding(
                kind=FindingKind.DUPLICATE_CONFLICT,
                severity=Severity.CRITICAL,
                column=None,
                evidence={"conflicting_feature_groups": conflicting},
            )
        )
    is_regression = task_type == TaskType.REGRESSION
    distribution = (
        {}
        if is_regression
        else {str(key): int(value) for key, value in target.value_counts(dropna=False).items()}
    )
    target_summary: dict[str, float] = {}
    if is_regression:
        numeric_target = pd.to_numeric(target, errors="raise")
        target_summary = {
            "min": float(numeric_target.min()),
            "max": float(numeric_target.max()),
            "mean": float(numeric_target.mean()),
            "std": float(numeric_target.std(ddof=0)),
        }
    return DataProfile(
        rows=len(features),
        features=len(features.columns),
        numeric_features=len(numeric),
        categorical_features=len(categorical),
        missing_cells=missing_cells,
        missing_percent=100 * missing_cells / total_cells,
        duplicate_rows=int(combined.duplicated().sum()),
        duplicate_feature_rows=int(features.duplicated().sum()),
        constant_features=constant,
        high_cardinality_features=high_cardinality,
        target_missing=int(target.isna().sum()),
        target_unique=int(target.nunique(dropna=True)),
        target_distribution=distribution,
        target_summary=target_summary,
        findings=tuple(findings),
    )


def detect_split_overlap(
    features: pd.DataFrame, train_indices: tuple[int, ...], test_indices: tuple[int, ...]
) -> Finding | None:
    train_hashes = set(pd.util.hash_pandas_object(features.iloc[list(train_indices)], index=False))
    test_hashes = set(pd.util.hash_pandas_object(features.iloc[list(test_indices)], index=False))
    overlap = train_hashes & test_hashes
    if not overlap:
        return None
    return Finding(
        kind=FindingKind.SPLIT_OVERLAP,
        severity=Severity.CRITICAL,
        column=None,
        evidence={"overlapping_feature_hashes": len(overlap)},
    )
