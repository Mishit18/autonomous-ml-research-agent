import numpy as np
import pandas as pd
import pytest

from experimentforge.domain.models import TaskType
from experimentforge.research.profiling import (
    FindingKind,
    detect_split_overlap,
    profile_data,
)


def test_profile_reports_quality_and_leakage_evidence() -> None:
    features = pd.DataFrame(
        {
            "age": [20, 20, 30, 30],
            "target_copy": ["no", "no", "yes", "yes"],
            "row_id": [1, 2, 3, 4],
            "constant": [1, 1, 1, 1],
            "missing": [1.0, np.nan, 2.0, np.nan],
        }
    )
    target = pd.Series(["no", "no", "yes", "yes"])
    profile = profile_data(features, target)
    kinds = {finding.kind for finding in profile.findings}
    assert profile.rows == 4
    assert profile.missing_cells == 2
    assert profile.constant_features == ("constant",)
    assert FindingKind.TARGET_COPY in kinds
    assert FindingKind.SUSPICIOUS_NAME in kinds
    assert FindingKind.IDENTIFIER in kinds


def test_profile_detects_conflicting_duplicate_features() -> None:
    features = pd.DataFrame({"x": [1, 1, 2], "kind": ["a", "a", "b"]})
    target = pd.Series([0, 1, 1])
    profile = profile_data(features, target)
    assert FindingKind.DUPLICATE_CONFLICT in {finding.kind for finding in profile.findings}
    assert profile.duplicate_feature_rows == 1


def test_split_overlap_uses_feature_hashes() -> None:
    features = pd.DataFrame({"x": [1, 2, 1], "y": ["a", "b", "a"]})
    assert detect_split_overlap(features, (0, 1), (2,)) is not None
    assert detect_split_overlap(features, (0,), (1,)) is None


def test_profile_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="identical"):
        profile_data(pd.DataFrame({"x": [1]}), pd.Series([1, 2]))


def test_regression_profile_uses_compact_numeric_summary() -> None:
    profile = profile_data(
        pd.DataFrame({"x": [1, 2, 3]}),
        pd.Series([10.0, 20.0, 30.0]),
        TaskType.REGRESSION,
    )
    assert profile.target_distribution == {}
    assert profile.target_summary["mean"] == 20.0
    assert profile.target_summary["std"] == pytest.approx(8.1649658)
