"""Minimal, auditable OpenML acquisition and deterministic task selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from experimentforge.domain.models import TaskType

API_ROOT = "https://www.openml.org/api/v1/json"
ALLOWED_DOWNLOAD_HOSTS = frozenset({"openml.org", "www.openml.org"})
SELECTION_ALGORITHM = "cells10m-then-maximin-minmax-v1"
MAX_DATASET_CELLS = 10_000_000
MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024
QUALITY_NAMES = (
    "NumberOfInstances",
    "NumberOfFeatures",
    "PercentageOfMissingValues",
    "NumberOfSymbolicFeatures",
    "NumberOfClasses",
)


class AcquisitionError(RuntimeError):
    """Raised when remote data cannot be verified and safely cached."""


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str
    suite_id: int
    task_id: int
    task_type: TaskType
    dataset_id: int
    dataset_name: str
    dataset_version: int
    target: str
    license: str | None
    source_url: HttpUrl
    source_md5: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    split_url: HttpUrl
    split_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    rows: int
    features: int
    cached_total_columns: int | None = None
    schema_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    missing_percent: float
    symbolic_features: int
    classes: int | None
    selection_rank: int
    suite_selection_rank: int = Field(default=1, ge=1)
    benchmark_split: Literal["development", "locked"] = "development"


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    selection_algorithm: str = SELECTION_ALGORITHM
    selection_seed: int = 20261214
    entries: tuple[ManifestEntry, ...]


@dataclass(frozen=True)
class Candidate:
    suite: str
    suite_id: int
    task_id: int
    task_type: TaskType
    dataset_id: int
    dataset_name: str
    dataset_version: int
    target: str
    license: str | None
    source_url: str
    source_md5: str | None
    split_url: str
    rows: int
    features: int
    missing_percent: float
    symbolic_features: int
    classes: int | None

    @property
    def vector(self) -> tuple[float, ...]:
        return (
            math.log1p(self.rows),
            math.log1p(self.features),
            self.missing_percent,
            self.symbolic_features / max(self.features, 1),
            float(self.classes or 1),
        )


JsonFetcher = Callable[[str], Mapping[str, Any]]
BytesFetcher = Callable[[str], bytes]
CandidateLoader = Callable[[str, int, int, TaskType], Candidate]


def _verified_request(url: str) -> Request:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_DOWNLOAD_HOSTS:
        raise AcquisitionError(f"URL is outside the OpenML HTTPS allowlist: {url}")
    return Request(url, headers={"User-Agent": "ExperimentForge/0.1 (mishit1811@gmail.com)"})


def fetch_json(url: str) -> Mapping[str, Any]:
    with urlopen(_verified_request(url), timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise AcquisitionError("OpenML returned a non-object JSON document")
    return payload


def fetch_bytes(url: str) -> bytes:
    with urlopen(_verified_request(url), timeout=120) as response:
        declared_size = response.headers.get("Content-Length")
        if declared_size is not None and int(declared_size) > MAX_DOWNLOAD_BYTES:
            raise AcquisitionError(f"OpenML artifact exceeds the {MAX_DOWNLOAD_BYTES}-byte limit")
        chunks: list[bytes] = []
        received = 0
        while chunk := response.read(1024 * 1024):
            received += len(chunk)
            if received > MAX_DOWNLOAD_BYTES:
                raise AcquisitionError(
                    f"OpenML artifact exceeds the {MAX_DOWNLOAD_BYTES}-byte limit"
                )
            chunks.append(chunk)
        payload = b"".join(chunks)
    if not isinstance(payload, bytes):
        raise AcquisitionError("OpenML returned a non-bytes download")
    return payload


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def suite_task_ids(suite_id: int, json_fetcher: JsonFetcher = fetch_json) -> tuple[int, ...]:
    payload = json_fetcher(f"{API_ROOT}/study/{suite_id}")
    raw = payload["study"]["tasks"]["task_id"]
    return tuple(sorted(int(item) for item in _as_list(raw)))


def _task_source(task: Mapping[str, Any]) -> tuple[int, str, str]:
    source_inputs = [item for item in task["input"] if item["name"] == "source_data"]
    split_inputs = [item for item in task["input"] if item["name"] == "estimation_procedure"]
    if len(source_inputs) != 1 or len(split_inputs) != 1:
        raise AcquisitionError("task must contain exactly one source and split definition")
    source = source_inputs[0]["data_set"]
    split_url = split_inputs[0]["estimation_procedure"]["data_splits_url"]
    return int(source["data_set_id"]), str(source["target_feature"]), str(split_url)


def load_candidate(
    suite: str,
    suite_id: int,
    task_id: int,
    task_type: TaskType,
    json_fetcher: JsonFetcher = fetch_json,
) -> Candidate:
    task = json_fetcher(f"{API_ROOT}/task/{task_id}")["task"]
    dataset_id, target, split_url = _task_source(task)
    description = json_fetcher(f"{API_ROOT}/data/{dataset_id}")["data_set_description"]
    quality_items = json_fetcher(f"{API_ROOT}/data/qualities/{dataset_id}")["data_qualities"][
        "quality"
    ]
    qualities = {item["name"]: item.get("value") for item in _as_list(quality_items)}
    missing = [name for name in QUALITY_NAMES[:4] if qualities.get(name) in (None, "")]
    if missing:
        raise AcquisitionError(f"dataset {dataset_id} lacks selection qualities: {missing}")
    classes_value = qualities.get("NumberOfClasses")
    classes = int(float(str(classes_value))) if classes_value not in (None, "") else None
    resolved_task_type = task_type
    if task_type != TaskType.REGRESSION and classes is not None and classes > 2:
        resolved_task_type = TaskType.MULTICLASS
    return Candidate(
        suite=suite,
        suite_id=suite_id,
        task_id=task_id,
        task_type=resolved_task_type,
        dataset_id=dataset_id,
        dataset_name=str(description["name"]),
        dataset_version=int(description["version"]),
        target=target,
        license=description.get("licence"),
        source_url=str(description["url"]),
        source_md5=description.get("md5_checksum"),
        split_url=split_url,
        rows=int(float(str(qualities["NumberOfInstances"]))),
        features=int(float(str(qualities["NumberOfFeatures"]))),
        missing_percent=float(str(qualities["PercentageOfMissingValues"])),
        symbolic_features=int(float(str(qualities["NumberOfSymbolicFeatures"]))),
        classes=classes,
    )


def load_suite_candidates(
    suite: str,
    suite_id: int,
    task_type: TaskType,
    task_ids: Sequence[int],
    loader: CandidateLoader = load_candidate,
    max_workers: int = 8,
) -> tuple[Candidate, ...]:
    """Fetch independent metadata concurrently and return stable task order."""
    if not 1 <= max_workers <= 16:
        raise ValueError("max_workers must be between 1 and 16")
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="openml-metadata") as pool:
        futures = [pool.submit(loader, suite, suite_id, task_id, task_type) for task_id in task_ids]
        candidates = [future.result() for future in futures]
    return tuple(sorted(candidates, key=lambda item: item.task_id))


def feasible_candidates(
    candidates: Iterable[Candidate], max_cells: int = MAX_DATASET_CELLS
) -> tuple[Candidate, ...]:
    """Bound repeated benchmark cost using a transparent pre-selection ceiling."""
    if max_cells < 1:
        raise ValueError("max_cells must be positive")
    return tuple(
        candidate for candidate in candidates if candidate.rows * candidate.features <= max_cells
    )


def _normalize(candidates: Sequence[Candidate]) -> dict[int, tuple[float, ...]]:
    columns = tuple(zip(*(candidate.vector for candidate in candidates), strict=True))
    bounds = tuple((min(column), max(column)) for column in columns)
    normalized: dict[int, tuple[float, ...]] = {}
    for candidate in candidates:
        normalized[candidate.task_id] = tuple(
            0.0 if high == low else (value - low) / (high - low)
            for value, (low, high) in zip(candidate.vector, bounds, strict=True)
        )
    return normalized


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def select_diverse(candidates: Iterable[Candidate], count: int) -> tuple[Candidate, ...]:
    """Greedy maximin selection over normalized public metadata."""
    ordered = tuple(sorted(candidates, key=lambda item: item.task_id))
    if count < 1 or count > len(ordered):
        raise ValueError("count must be between one and the candidate population")
    normalized = _normalize(ordered)
    centroid = tuple(
        sum(vector[index] for vector in normalized.values()) / len(normalized)
        for index in range(len(next(iter(normalized.values()))))
    )
    first = max(
        ordered, key=lambda item: (_distance(normalized[item.task_id], centroid), -item.task_id)
    )
    selected = [first]
    remaining = [item for item in ordered if item != first]
    while len(selected) < count:
        choice = max(
            remaining,
            key=lambda item: (
                min(
                    _distance(normalized[item.task_id], normalized[chosen.task_id])
                    for chosen in selected
                ),
                -item.task_id,
            ),
        )
        selected.append(choice)
        remaining.remove(choice)
    return tuple(selected)


def _cache_verified(
    url: str,
    destination: Path,
    bytes_fetcher: BytesFetcher,
    expected_md5: str | None = None,
) -> str:
    if destination.exists():
        payload = destination.read_bytes()
    else:
        payload = bytes_fetcher(url)
    if (
        expected_md5 is not None
        and hashlib.md5(payload, usedforsecurity=False).hexdigest() != expected_md5
    ):
        raise AcquisitionError(f"cached or downloaded content failed its published MD5: {url}")
    digest = hashlib.sha256(payload).hexdigest()
    if destination.exists():
        return digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(dir=destination.parent, prefix=".download-")
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return digest


def _arff_schema(path: Path) -> tuple[int, str]:
    declarations: list[bytes] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            normalized = raw_line.strip()
            if normalized.lower().startswith(b"@data"):
                break
            if normalized.lower().startswith(b"@attribute"):
                declarations.append(normalized)
    canonical = b"\n".join(declarations)
    return len(declarations), hashlib.sha256(canonical).hexdigest()


def materialize_manifest(
    selected: Sequence[Candidate],
    cache_root: Path,
    bytes_fetcher: BytesFetcher = fetch_bytes,
) -> DatasetManifest:
    entries: list[ManifestEntry] = []
    suite_counts: Counter[str] = Counter()
    for rank, candidate in enumerate(selected, start=1):
        suite_counts[candidate.suite] += 1
        suite_rank = suite_counts[candidate.suite]
        task_root = cache_root / candidate.suite / str(candidate.task_id)
        source_hash = _cache_verified(
            candidate.source_url,
            task_root / "dataset.arff",
            bytes_fetcher,
            candidate.source_md5,
        )
        split_hash = _cache_verified(candidate.split_url, task_root / "splits.arff", bytes_fetcher)
        cached_columns, schema_hash = _arff_schema(task_root / "dataset.arff")
        entries.append(
            ManifestEntry(
                **candidate.__dict__,
                source_sha256=source_hash,
                split_sha256=split_hash,
                cached_total_columns=cached_columns,
                schema_sha256=schema_hash,
                selection_rank=rank,
                suite_selection_rank=suite_rank,
                benchmark_split="development" if suite_rank <= 4 else "locked",
            )
        )
    return DatasetManifest(entries=tuple(entries))


def write_manifest(manifest: DatasetManifest, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    destination.write_text(content, encoding="utf-8", newline="\n")


def enrich_manifest_schema(manifest: DatasetManifest, cache_root: Path) -> DatasetManifest:
    entries: list[ManifestEntry] = []
    for entry in manifest.entries:
        dataset_path = cache_root / entry.suite / str(entry.task_id) / "dataset.arff"
        if not dataset_path.is_file():
            raise AcquisitionError(f"cannot derive schema; cache is missing: {dataset_path}")
        column_count, schema_hash = _arff_schema(dataset_path)
        entries.append(
            entry.model_copy(
                update={
                    "cached_total_columns": column_count,
                    "schema_sha256": schema_hash,
                }
            )
        )
    return manifest.model_copy(update={"entries": tuple(entries)})


def validate_locked_manifest(manifest: DatasetManifest, tasks_per_suite: int = 12) -> None:
    expected = {"OpenML-CC18": tasks_per_suite, "OpenML-CTR23": tasks_per_suite}
    actual = {suite: sum(entry.suite == suite for entry in manifest.entries) for suite in expected}
    if actual != expected or len(manifest.entries) != sum(expected.values()):
        raise AcquisitionError(f"locked suite counts differ: expected {expected}, found {actual}")
    task_keys = {(entry.suite, entry.task_id) for entry in manifest.entries}
    if len(task_keys) != len(manifest.entries):
        raise AcquisitionError("locked manifest contains duplicate task IDs")
    expected_ranks = set(range(1, tasks_per_suite + 1))
    development_target = min(4, tasks_per_suite)
    for suite in expected:
        entries = [entry for entry in manifest.entries if entry.suite == suite]
        ranks = {entry.suite_selection_rank for entry in entries}
        if ranks != expected_ranks:
            raise AcquisitionError(f"{suite} suite selection ranks are incomplete or duplicated")
        development = sum(entry.benchmark_split == "development" for entry in entries)
        locked = sum(entry.benchmark_split == "locked" for entry in entries)
        if (development, locked) != (
            development_target,
            tasks_per_suite - development_target,
        ):
            raise AcquisitionError(
                f"{suite} benchmark split differs: expected {development_target}/"
                f"{tasks_per_suite - development_target}, "
                f"found {development}/{locked}"
            )
        if any(
            entry.benchmark_split
            != ("development" if entry.suite_selection_rank <= development_target else "locked")
            for entry in entries
        ):
            raise AcquisitionError(f"{suite} benchmark split does not match its fixed rank rule")
    if any(entry.rows * entry.features > MAX_DATASET_CELLS for entry in manifest.entries):
        raise AcquisitionError("locked manifest violates the compute-feasibility ceiling")
    if any(
        entry.cached_total_columns is None
        or entry.cached_total_columns < 2
        or entry.schema_sha256 is None
        for entry in manifest.entries
    ):
        raise AcquisitionError("locked manifest lacks independently derived schema evidence")


def verify_cached_manifest(manifest: DatasetManifest, cache_root: Path) -> None:
    failures: list[str] = []
    for entry in manifest.entries:
        task_root = cache_root / entry.suite / str(entry.task_id)
        expected_files = (
            (task_root / "dataset.arff", entry.source_sha256),
            (task_root / "splits.arff", entry.split_sha256),
        )
        for path, expected_hash in expected_files:
            if not path.is_file():
                failures.append(f"missing: {path}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                failures.append(f"digest mismatch: {path}")
    if failures:
        raise AcquisitionError("cache verification failed:\n" + "\n".join(failures))
