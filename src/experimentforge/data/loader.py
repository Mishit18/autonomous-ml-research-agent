"""Load pinned OpenML ARFF datasets and their official resampling splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from experimentforge.data.openml import ManifestEntry


class DatasetLoadError(RuntimeError):
    """Raised when a cached dataset contradicts its locked manifest."""


@dataclass(frozen=True)
class OfficialSplit:
    repeat: int
    fold: int
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(frozen=True)
class LoadedTask:
    entry: ManifestEntry
    features: pd.DataFrame
    target: pd.Series
    splits: tuple[OfficialSplit, ...]


def _decode(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    return value


def _read_arff(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DatasetLoadError(f"cached ARFF file is missing: {path}")
    records, _metadata = arff.loadarff(path)
    frame = pd.DataFrame(records)
    for column in frame.select_dtypes(include=[object]).columns:
        frame[column] = frame[column].map(_decode)
    return frame.replace("?", np.nan)


def load_splits(path: Path, row_count: int) -> tuple[OfficialSplit, ...]:
    frame = _read_arff(path)
    required = {"type", "rowid", "repeat", "fold"}
    if set(frame.columns) != required:
        raise DatasetLoadError(f"unexpected split columns: {list(frame.columns)}")
    frame = frame.astype({"rowid": int, "repeat": int, "fold": int})
    splits: list[OfficialSplit] = []
    for (repeat, fold), group in frame.groupby(["repeat", "fold"], sort=True):
        train = tuple(int(value) for value in group.loc[group["type"] == "TRAIN", "rowid"])
        test = tuple(int(value) for value in group.loc[group["type"] == "TEST", "rowid"])
        if not train or not test:
            raise DatasetLoadError(f"empty partition in repeat={repeat}, fold={fold}")
        if set(train) & set(test):
            raise DatasetLoadError(f"overlapping partition in repeat={repeat}, fold={fold}")
        if set(train) | set(test) != set(range(row_count)):
            raise DatasetLoadError(f"incomplete partition in repeat={repeat}, fold={fold}")
        splits.append(OfficialSplit(int(repeat), int(fold), train, test))
    if not splits:
        raise DatasetLoadError("split file contains no resampling partitions")
    return tuple(splits)


def load_task(entry: ManifestEntry, cache_root: Path) -> LoadedTask:
    task_root = cache_root / entry.suite / str(entry.task_id)
    frame = _read_arff(task_root / "dataset.arff")
    if entry.target not in frame.columns:
        raise DatasetLoadError(f"target {entry.target!r} is absent from cached dataset")
    if len(frame) != entry.rows:
        raise DatasetLoadError(
            f"manifest declares {entry.rows} rows but cache contains {len(frame)}"
        )
    target = frame.pop(entry.target)
    predictor_count = len(frame.columns)
    actual_columns = predictor_count + 1
    if entry.cached_total_columns is not None and entry.cached_total_columns != actual_columns:
        expected_columns = entry.cached_total_columns
        raise DatasetLoadError(
            f"manifest pins {expected_columns} columns but cache contains {actual_columns}"
        )
    splits = load_splits(task_root / "splits.arff", len(frame))
    return LoadedTask(entry=entry, features=frame, target=target, splits=splits)
