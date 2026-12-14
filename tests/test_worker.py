from pathlib import Path

import pytest

from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType
from experimentforge.execution.sandbox import WorkerRequest
from experimentforge.execution.worker import execute_request


def entry() -> ManifestEntry:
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
        source_sha256="a" * 64,
        split_url="https://openml.org/split/7",
        split_sha256="b" * 64,
        rows=8,
        features=2,
        cached_total_columns=2,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=1,
        classes=2,
        selection_rank=1,
    )


def prepare(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    cache = tmp_path / "cache"
    task_root = cache / "OpenML-CC18" / "7"
    task_root.mkdir(parents=True)
    (task_root / "dataset.arff").write_text(
        "@relation tiny\n@attribute x numeric\n@attribute class {no,yes}\n@data\n"
        "0,no\n1,yes\n2,no\n3,yes\n4,no\n5,yes\n6,no\n7,yes\n",
        encoding="utf-8",
    )
    (task_root / "splits.arff").write_text(
        "@relation splits\n@attribute type {TRAIN,TEST}\n@attribute rowid numeric\n"
        "@attribute repeat numeric\n@attribute fold numeric\n@data\n"
        "TRAIN,0,0,0\nTRAIN,1,0,0\nTRAIN,2,0,0\nTRAIN,3,0,0\n"
        "TEST,4,0,0\nTEST,5,0,0\nTEST,6,0,0\nTEST,7,0,0\n",
        encoding="utf-8",
    )
    item = entry()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(DatasetManifest(entries=(item,)).model_dump_json(), encoding="utf-8")
    spec = ExperimentSpec(
        dataset=DatasetRef(
            suite="OpenML-CC18",
            task_id=7,
            dataset_id=17,
            dataset_version=1,
            target="class",
            task_type=TaskType.BINARY,
            sha256="a" * 64,
        ),
        primary_metric="roc_auc",
        model_family="linear",
        workspace="run",
    )
    request = tmp_path / "request.json"
    request.write_text(WorkerRequest(spec=spec, max_splits=1).model_dump_json(), encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()
    return request, manifest, cache, output


def test_worker_executes_typed_request_from_pinned_cache(tmp_path: Path) -> None:
    request, manifest, cache, output = prepare(tmp_path)
    execute_request(request, manifest, cache, output)
    assert (output / "run" / "run.json").is_file()
    assert '"status":"completed"' in (output / "run" / "state.json").read_text()


def test_worker_rejects_ambiguous_manifest_task(tmp_path: Path) -> None:
    request, manifest, cache, output = prepare(tmp_path)
    manifest.write_text(DatasetManifest(entries=(entry(), entry())).model_dump_json())
    with pytest.raises(RuntimeError, match="exactly one"):
        execute_request(request, manifest, cache, output)
