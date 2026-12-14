from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from experimentforge.data.loader import LoadedTask, OfficialSplit
from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import TaskType
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import (
    DockerWorkerRunner,
    IsolatedExperimentEngine,
    WorkerOutcome,
    WorkerRequest,
)
from experimentforge.research.benchmark import (
    BenchmarkProtocol,
    BenchmarkRunner,
    replay_benchmark_champions,
    validate_benchmark_freeze,
    verify_benchmark_evidence,
)


def loaded_task() -> LoadedTask:
    entry = ManifestEntry(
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
        rows=20,
        features=2,
        cached_total_columns=3,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=1,
        classes=2,
        selection_rank=1,
        suite_selection_rank=1,
        benchmark_split="development",
    )
    features = pd.DataFrame({"x": range(20), "kind": ["a", "b"] * 10})
    target = pd.Series(["no", "yes"] * 10)
    split = OfficialSplit(0, 0, tuple(range(16)), tuple(range(16, 20)))
    return LoadedTask(entry, features, target, (split,))


def test_benchmark_v2_adds_bounded_linear_search_without_changing_baseline() -> None:
    protocol = BenchmarkProtocol(partition="development")
    assert protocol.protocol_id == "benchmark-v2"
    assert protocol.candidate_families == (
        "linear",
        "hist_gradient_boosting",
        "extra_trees",
    )
    assert protocol.trials_per_family == 4


def test_benchmark_is_resumable_normalized_and_evidence_backed(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    manifest = DatasetManifest(entries=(task.entry,))
    monkeypatch.setattr("experimentforge.research.benchmark.load_task", lambda *_: task)  # type: ignore[attr-defined]
    protocol = BenchmarkProtocol(
        partition="development",
        max_splits=1,
        trials_per_family=1,
        study_timeout_seconds=30,
        paired_bootstrap_samples=200,
        task_bootstrap_samples=1_000,
        candidate_families=("hist_gradient_boosting",),
    )
    runner = BenchmarkRunner(
        manifest=manifest,
        cache_root=tmp_path / "cache",
        output_root=tmp_path / "benchmark",
        protocol=protocol,
    )
    first = runner.run()
    second = runner.run()
    assert first.completed_tasks == 1
    assert not first.failures
    assert first.protocol_sha256 == protocol.sha256
    assert first.tasks[0].candidates[0].family == "hist_gradient_boosting"
    assert second.tasks[0] == first.tasks[0]
    assert (tmp_path / "benchmark" / "summary.json").is_file()
    assert (tmp_path / "benchmark" / "tasks" / "task-7.json").is_file()
    verification = verify_benchmark_evidence(
        tmp_path / "benchmark", manifest=manifest
    )
    assert verification.passed
    assert verification.verified_tasks == 1
    assert verification.verified_workspaces == 3
    assert verification.verified_artifacts == 12


def test_benchmark_evidence_verification_rejects_tampered_artifact(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    manifest = DatasetManifest(entries=(task.entry,))
    monkeypatch.setattr("experimentforge.research.benchmark.load_task", lambda *_: task)  # type: ignore[attr-defined]
    runner = BenchmarkRunner(
        manifest=manifest,
        cache_root=tmp_path / "cache",
        output_root=tmp_path / "benchmark",
        protocol=BenchmarkProtocol(
            partition="development",
            max_splits=1,
            trials_per_family=1,
            study_timeout_seconds=30,
            paired_bootstrap_samples=200,
            task_bootstrap_samples=1_000,
            candidate_families=("linear",),
        ),
    )
    runner.run()
    result = tmp_path / "benchmark" / "workspaces" / "task-7" / "linear" / "result.json"
    result.write_text("{}\n", encoding="utf-8")
    with pytest.raises(Exception, match="digest mismatch"):
        verify_benchmark_evidence(tmp_path / "benchmark", manifest=manifest)


def test_benchmark_records_task_failures_without_losing_summary(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    manifest = DatasetManifest(entries=(task.entry,))

    def fail(*_args: object) -> None:
        raise RuntimeError("controlled load failure")

    monkeypatch.setattr("experimentforge.research.benchmark.load_task", fail)  # type: ignore[attr-defined]
    summary = BenchmarkRunner(
        manifest=manifest,
        cache_root=tmp_path / "cache",
        output_root=tmp_path / "benchmark",
        protocol=BenchmarkProtocol(
            partition="development",
            max_splits=1,
            trials_per_family=1,
            task_bootstrap_samples=1_000,
        ),
    ).run()
    assert summary.completed_tasks == 0
    assert summary.failures[0].message == "controlled load failure"
    assert (tmp_path / "benchmark" / "summary.json").is_file()


def test_locked_benchmark_rejects_native_engine(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="locked benchmarks require"):
        BenchmarkRunner(
            manifest=DatasetManifest(entries=()),
            cache_root=tmp_path / "cache",
            output_root=tmp_path / "benchmark",
            protocol=BenchmarkProtocol(partition="locked"),
        )


def test_locked_champion_replay_is_isolated_exact_and_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    development = loaded_task()
    entry = development.entry.model_copy(update={"benchmark_split": "locked"})
    task = LoadedTask(entry, development.features, development.target, development.splits)
    manifest = DatasetManifest(entries=(entry,))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)

    def run_worker(worker_request: WorkerRequest, **kwargs: object) -> WorkerOutcome:
        output_root = kwargs["output_root"]
        assert isinstance(output_root, Path)
        ExperimentEngine(output_root).execute(
            worker_request.spec, task, max_splits=worker_request.max_splits
        )
        return WorkerOutcome(
            container_name="bounded-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
        )

    runner.run.side_effect = run_worker
    benchmark_root = tmp_path / "benchmark"
    engine = IsolatedExperimentEngine(
        benchmark_root / "workspaces",
        runner=runner,
        manifest_file=manifest_path,
        cache_root=cache,
        control_root=tmp_path / "control",
    )
    monkeypatch.setattr("experimentforge.research.benchmark.load_task", lambda *_: task)
    protocol = BenchmarkProtocol(
        partition="locked",
        max_splits=1,
        trials_per_family=1,
        study_timeout_seconds=30,
        paired_bootstrap_samples=200,
        task_bootstrap_samples=1_000,
        candidate_families=("linear",),
    )
    benchmark = BenchmarkRunner(
        manifest=manifest,
        cache_root=cache,
        output_root=benchmark_root,
        protocol=protocol,
        engine=engine,
    ).run()
    assert benchmark.completed_tasks == 1
    first = replay_benchmark_champions(
        benchmark_root,
        manifest=manifest,
        cache_root=cache,
        engine=engine,
    )
    calls_after_first = runner.run.call_count
    second = replay_benchmark_champions(
        benchmark_root,
        manifest=manifest,
        cache_root=cache,
        engine=engine,
    )
    assert first.passed
    assert first.agreement_rate == 1.0
    assert first.outcomes[0].replay.max_absolute_delta == 0.0
    assert second == first
    assert runner.run.call_count == calls_after_first


def test_locked_benchmark_freeze_validates_all_pinned_inputs() -> None:
    image = "sha256:bc30b4828b71ce56a904a88fb8acfeed4728189ecd8f0b3d03f3670fae647011"
    freeze = validate_benchmark_freeze(
        Path("data/benchmarks/benchmark-v2-freeze.json"),
        protocol=BenchmarkProtocol(partition="locked"),
        manifest_path=Path("data/manifests/benchmark-v1.json"),
        worker_image=image,
        repository_root=Path.cwd(),
    )
    assert freeze.worker.image_id == image
    with pytest.raises(ValueError, match="frozen image ID"):
        validate_benchmark_freeze(
            Path("data/benchmarks/benchmark-v2-freeze.json"),
            protocol=BenchmarkProtocol(partition="locked"),
            manifest_path=Path("data/manifests/benchmark-v1.json"),
            worker_image="sha256:" + "0" * 64,
            repository_root=Path.cwd(),
        )
