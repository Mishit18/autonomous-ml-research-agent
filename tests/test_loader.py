from pathlib import Path

import pytest

from experimentforge.data.loader import DatasetLoadError, load_splits, load_task
from experimentforge.data.openml import ManifestEntry
from experimentforge.domain.models import TaskType


def entry(rows: int = 4) -> ManifestEntry:
    return ManifestEntry(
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
        source_md5=None,
        source_sha256="a" * 64,
        split_url="https://openml.org/split/7",
        split_sha256="b" * 64,
        rows=rows,
        features=3,
        cached_total_columns=3,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=2,
        classes=2,
        selection_rank=1,
    )


def write_task(root: Path, dataset_rows: str, split_rows: str) -> Path:
    task_root = root / "OpenML-CC18" / "7"
    task_root.mkdir(parents=True)
    (task_root / "dataset.arff").write_text(
        "@relation tiny\n@attribute amount numeric\n@attribute color {red,blue}\n"
        "@attribute class {no,yes}\n@data\n" + dataset_rows,
        encoding="utf-8",
    )
    (task_root / "splits.arff").write_text(
        "@relation splits\n@attribute type {TRAIN,TEST}\n@attribute rowid numeric\n"
        "@attribute repeat numeric\n@attribute fold numeric\n@data\n" + split_rows,
        encoding="utf-8",
    )
    return task_root


def test_load_task_decodes_categories_and_official_split(tmp_path: Path) -> None:
    write_task(
        tmp_path,
        "1,red,no\n2,blue,yes\n?,red,no\n4,blue,yes\n",
        "TRAIN,0,0,0\nTRAIN,1,0,0\nTEST,2,0,0\nTEST,3,0,0\n",
    )
    loaded = load_task(entry(), tmp_path)
    assert list(loaded.features.columns) == ["amount", "color"]
    assert loaded.features.loc[0, "color"] == "red"
    assert loaded.features["amount"].isna().sum() == 1
    assert loaded.splits[0].train_indices == (0, 1)
    predictors_only = entry().model_copy(update={"features": 2})
    assert len(load_task(predictors_only, tmp_path).features.columns) == 2


def test_loader_rejects_manifest_and_split_contradictions(tmp_path: Path) -> None:
    task_root = write_task(
        tmp_path,
        "1,red,no\n2,blue,yes\n3,red,no\n4,blue,yes\n",
        "TRAIN,0,0,0\nTRAIN,1,0,0\nTEST,1,0,0\nTEST,3,0,0\n",
    )
    with pytest.raises(DatasetLoadError, match="overlapping"):
        load_splits(task_root / "splits.arff", 4)
    with pytest.raises(DatasetLoadError, match="declares 3 rows"):
        load_task(entry(rows=3), tmp_path)
    wrong_schema = entry().model_copy(update={"cached_total_columns": 4})
    with pytest.raises(DatasetLoadError, match="pins 4 columns"):
        load_task(wrong_schema, tmp_path)


def test_loader_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="missing"):
        load_task(entry(), tmp_path)
