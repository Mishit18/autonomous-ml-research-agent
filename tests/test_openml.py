from pathlib import Path

import pytest

from experimentforge.data.openml import (
    AcquisitionError,
    Candidate,
    DatasetManifest,
    _cache_verified,
    _verified_request,
    enrich_manifest_schema,
    feasible_candidates,
    fetch_bytes,
    load_candidate,
    load_suite_candidates,
    materialize_manifest,
    select_diverse,
    suite_task_ids,
    validate_locked_manifest,
    verify_cached_manifest,
    write_manifest,
)
from experimentforge.domain.models import TaskType


def candidate(task_id: int, rows: int, features: int, missing: float = 0) -> Candidate:
    return Candidate(
        suite="OpenML-CC18",
        suite_id=99,
        task_id=task_id,
        task_type=TaskType.BINARY,
        dataset_id=task_id + 100,
        dataset_name=f"data-{task_id}",
        dataset_version=1,
        target="class",
        license="Public",
        source_url=f"https://www.openml.org/data/{task_id}",
        source_md5=None,
        split_url=f"https://openml.org/splits/{task_id}",
        rows=rows,
        features=features,
        missing_percent=missing,
        symbolic_features=0,
        classes=2,
    )


def test_suite_ids_are_sorted_and_scalar_safe() -> None:
    def fetch(_url: str) -> dict[str, object]:
        return {"study": {"tasks": {"task_id": ["9", "2"]}}}

    assert suite_task_ids(99, fetch) == (2, 9)

    def scalar(_url: str) -> dict[str, object]:
        return {"study": {"tasks": {"task_id": "7"}}}

    assert suite_task_ids(99, scalar) == (7,)


def test_selection_is_deterministic_and_diverse() -> None:
    population = (
        candidate(1, 500, 5),
        candidate(2, 1_000, 10),
        candidate(3, 10_000, 100),
        candidate(4, 100_000, 1_000, 25),
    )
    first = select_diverse(population, 3)
    second = select_diverse(reversed(population), 3)
    assert [item.task_id for item in first] == [item.task_id for item in second]
    assert {1, 4}.issubset({item.task_id for item in first})


def test_concurrent_loader_returns_stable_order() -> None:
    def loader(_suite: str, _suite_id: int, task_id: int, _type: TaskType) -> Candidate:
        return candidate(task_id, 500 + task_id, 5)

    loaded = load_suite_candidates(
        "OpenML-CC18", 99, TaskType.BINARY, (9, 2, 5), loader, max_workers=2
    )
    assert [item.task_id for item in loaded] == [2, 5, 9]
    with pytest.raises(ValueError, match="max_workers"):
        load_suite_candidates("OpenML-CC18", 99, TaskType.BINARY, (), loader, max_workers=0)


def test_feasibility_ceiling_excludes_repeatedly_impractical_tasks() -> None:
    small = candidate(1, 1_000, 20)
    huge = candidate(2, 100_000, 2_000)
    assert feasible_candidates((small, huge)) == (small,)
    with pytest.raises(ValueError, match="positive"):
        feasible_candidates((small,), 0)


@pytest.mark.parametrize("count", [0, 5])
def test_invalid_selection_size_is_rejected(count: int) -> None:
    with pytest.raises(ValueError, match="candidate population"):
        select_diverse((candidate(1, 500, 5),), count)


def test_download_hosts_are_allowlisted() -> None:
    assert _verified_request("https://openml.org/data/1").full_url.startswith("https://")
    with pytest.raises(AcquisitionError, match="allowlist"):
        _verified_request("https://example.com/data")
    with pytest.raises(AcquisitionError, match="allowlist"):
        _verified_request("http://openml.org/data")


class FakeResponse:
    def __init__(self, chunks: list[bytes], declared_size: int | None = None) -> None:
        self.chunks = iter(chunks)
        self.headers = {} if declared_size is None else {"Content-Length": str(declared_size)}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, _size: int) -> bytes:
        return next(self.chunks, b"")


def test_streamed_fetch_enforces_declared_and_observed_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("experimentforge.data.openml.MAX_DOWNLOAD_BYTES", 3)
    monkeypatch.setattr(
        "experimentforge.data.openml.urlopen", lambda *_args, **_kwargs: FakeResponse([b"a", b"b"])
    )
    assert fetch_bytes("https://openml.org/data") == b"ab"

    monkeypatch.setattr(
        "experimentforge.data.openml.urlopen",
        lambda *_args, **_kwargs: FakeResponse([], 4),
    )
    with pytest.raises(AcquisitionError, match="exceeds"):
        fetch_bytes("https://openml.org/data")

    monkeypatch.setattr(
        "experimentforge.data.openml.urlopen",
        lambda *_args, **_kwargs: FakeResponse([b"xxxx"]),
    )
    with pytest.raises(AcquisitionError, match="exceeds"):
        fetch_bytes("https://openml.org/data")


def test_cache_and_manifest_are_content_addressed(tmp_path: Path) -> None:
    calls = 0

    def fetch(url: str) -> bytes:
        nonlocal calls
        calls += 1
        return url.encode()

    chosen = (candidate(1, 500, 5),)
    manifest = materialize_manifest(chosen, tmp_path, fetch)
    repeated = materialize_manifest(chosen, tmp_path, fetch)
    assert calls == 2
    assert manifest == repeated
    validated = DatasetManifest.model_validate(manifest.model_dump())
    assert len(validated.entries) == 1


def test_existing_cache_hash_is_recomputed(tmp_path: Path) -> None:
    target = tmp_path / "artifact"
    target.write_bytes(b"cached")
    digest = _cache_verified(
        target.as_uri().replace("file://", "https://openml.org"), target, lambda _: b"new"
    )
    assert digest == "3673014e72b67383be302485694555a57ad393afdebaed6ded110a775bd0556d"


def test_published_md5_rejects_changed_cache(tmp_path: Path) -> None:
    target = tmp_path / "artifact"
    target.write_bytes(b"changed")
    with pytest.raises(AcquisitionError, match="published MD5"):
        _cache_verified("https://openml.org/data", target, lambda _: b"unused", "0" * 32)


def test_load_candidate_parses_openml_shapes_and_multiclass() -> None:
    responses: dict[str, dict[str, object]] = {
        "/task/7": {
            "task": {
                "input": [
                    {
                        "name": "source_data",
                        "data_set": {"data_set_id": "17", "target_feature": "class"},
                    },
                    {
                        "name": "estimation_procedure",
                        "estimation_procedure": {"data_splits_url": "https://openml.org/split/7"},
                    },
                ]
            }
        },
        "/data/17": {
            "data_set_description": {
                "name": "demo",
                "version": "2",
                "url": "https://openml.org/data/17",
                "md5_checksum": "a" * 32,
                "licence": "CC0",
            }
        },
        "/data/qualities/17": {
            "data_qualities": {
                "quality": [
                    {"name": "NumberOfInstances", "value": "1000"},
                    {"name": "NumberOfFeatures", "value": "20"},
                    {"name": "PercentageOfMissingValues", "value": "1.5"},
                    {"name": "NumberOfSymbolicFeatures", "value": "3"},
                    {"name": "NumberOfClasses", "value": "4"},
                ]
            }
        },
    }

    def fetch(url: str) -> dict[str, object]:
        return responses[next(key for key in responses if url.endswith(key))]

    loaded = load_candidate("OpenML-CC18", 99, 7, TaskType.BINARY, fetch)
    assert loaded.task_type == TaskType.MULTICLASS
    assert loaded.rows == 1000
    assert loaded.source_md5 == "a" * 32


def test_missing_quality_is_rejected() -> None:
    def fetch(url: str) -> dict[str, object]:
        if url.endswith("/task/1"):
            return {
                "task": {
                    "input": [
                        {
                            "name": "source_data",
                            "data_set": {"data_set_id": "1", "target_feature": "y"},
                        },
                        {
                            "name": "estimation_procedure",
                            "estimation_procedure": {"data_splits_url": "https://openml.org/split"},
                        },
                    ]
                }
            }
        if url.endswith("/data/1"):
            return {
                "data_set_description": {
                    "name": "bad",
                    "version": "1",
                    "url": "https://openml.org/data",
                }
            }
        return {"data_qualities": {"quality": []}}

    with pytest.raises(AcquisitionError, match="lacks selection qualities"):
        load_candidate("OpenML-CC18", 99, 1, TaskType.BINARY, fetch)


def test_manifest_is_written_as_valid_json(tmp_path: Path) -> None:
    manifest = materialize_manifest(
        (candidate(1, 500, 5),), tmp_path / "cache", lambda url: url.encode()
    )
    output = tmp_path / "nested" / "manifest.json"
    write_manifest(manifest, output)
    loaded = DatasetManifest.model_validate_json(output.read_text(encoding="utf-8"))
    assert loaded == manifest
    with pytest.raises(AcquisitionError, match="suite counts"):
        validate_locked_manifest(loaded)


def test_committed_manifest_has_fixed_balanced_development_and_locked_tasks() -> None:
    manifest = DatasetManifest.model_validate_json(
        Path("data/manifests/benchmark-v1.json").read_text(encoding="utf-8")
    )
    validate_locked_manifest(manifest)
    assert manifest.schema_version == 2
    for suite in ("OpenML-CC18", "OpenML-CTR23"):
        entries = [entry for entry in manifest.entries if entry.suite == suite]
        assert sum(entry.benchmark_split == "development" for entry in entries) == 4
        assert sum(entry.benchmark_split == "locked" for entry in entries) == 8
        assert {entry.suite_selection_rank for entry in entries} == set(range(1, 13))


def test_cache_verifier_detects_missing_and_changed_files(tmp_path: Path) -> None:
    manifest = materialize_manifest(
        (candidate(1, 500, 5),), tmp_path / "cache", lambda url: url.encode()
    )
    verify_cached_manifest(manifest, tmp_path / "cache")
    dataset = tmp_path / "cache" / "OpenML-CC18" / "1" / "dataset.arff"
    dataset.write_bytes(b"changed")
    with pytest.raises(AcquisitionError, match="digest mismatch"):
        verify_cached_manifest(manifest, tmp_path / "cache")
    dataset.unlink()
    with pytest.raises(AcquisitionError, match="missing"):
        verify_cached_manifest(manifest, tmp_path / "cache")


def test_schema_enrichment_is_offline_and_evidence_backed(tmp_path: Path) -> None:
    manifest = materialize_manifest(
        (candidate(1, 500, 5),),
        tmp_path / "cache",
        lambda _url: b"@relation x\n@attribute a numeric\n@attribute y numeric\n@data\n1,2\n",
    )
    enriched = enrich_manifest_schema(manifest, tmp_path / "cache")
    assert enriched.entries[0].cached_total_columns == 2
    assert enriched.entries[0].schema_sha256 is not None
    missing = tmp_path / "cache" / "OpenML-CC18" / "1" / "dataset.arff"
    missing.unlink()
    with pytest.raises(AcquisitionError, match="cannot derive schema"):
        enrich_manifest_schema(manifest, tmp_path / "cache")
