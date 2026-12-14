"""Resumable, task-normalized benchmark protocol for the release agent."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from experimentforge.data.loader import LoadedTask, load_task
from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import DatasetRef, ExperimentResources, ExperimentSpec, TaskType
from experimentforge.execution.engine import ExperimentEngine, ReplayRecord
from experimentforge.execution.sandbox import IsolatedExperimentEngine
from experimentforge.optimization.study import OptunaStudyRunner, StudyBudget
from experimentforge.research.baselines import BaselineResult
from experimentforge.research.comparison import (
    ComparisonDecision,
    ComparisonResult,
    compare_results,
    result_from_mapping,
)


class BenchmarkProtocol(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol_id: Literal["benchmark-v1", "benchmark-v2"] = "benchmark-v2"
    partition: Literal["development", "locked"]
    max_splits: int = Field(default=3, ge=1, le=100)
    trials_per_family: int = Field(default=4, ge=1, le=100)
    study_timeout_seconds: int = Field(default=1_800, ge=10, le=86_400)
    paired_bootstrap_samples: int = Field(default=2_000, ge=100, le=100_000)
    task_bootstrap_samples: int = Field(default=10_000, ge=1_000, le=100_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    candidate_families: tuple[
        Literal["linear", "hist_gradient_boosting", "extra_trees"], ...
    ] = (
        "linear",
        "hist_gradient_boosting",
        "extra_trees",
    )

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(payload).hexdigest()


class FrozenWorker(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    image_id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    dockerfile_path: str
    dockerfile_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    runtime_lock_path: str
    runtime_lock_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    locked_packages_excluding_project_and_torch: int
    pip_version: str
    torch_version: str
    package_lock_differences: int


class FrozenSmokeValidation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    model_family: str
    official_folds: int
    metric: str
    score: float
    status: Literal["completed"]
    artifact_hashes_verified: Literal[True]


class BenchmarkFreeze(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1]
    freeze_id: str
    frozen_at: str
    source_commit: str = Field(pattern=r"^[a-f0-9]{40}$")
    protocol_id: str
    protocol_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    manifest_path: str
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    worker: FrozenWorker
    smoke_validation: FrozenSmokeValidation
    locked_partition_opened: Literal[False]


def validate_benchmark_freeze(
    freeze_path: Path,
    *,
    protocol: BenchmarkProtocol,
    manifest_path: Path,
    worker_image: str,
    repository_root: Path,
) -> BenchmarkFreeze:
    freeze = BenchmarkFreeze.model_validate_json(freeze_path.read_text(encoding="utf-8"))
    if protocol.partition != "locked":
        raise ValueError("benchmark freeze validation is only valid for the locked partition")
    if freeze.protocol_id != protocol.protocol_id or freeze.protocol_sha256 != protocol.sha256:
        raise ValueError("active benchmark protocol differs from the frozen protocol")
    if worker_image != freeze.worker.image_id:
        raise ValueError("active worker image differs from the frozen image ID")
    checks = (
        (manifest_path, freeze.manifest_sha256, "manifest"),
        (
            repository_root / freeze.worker.dockerfile_path,
            freeze.worker.dockerfile_sha256,
            "worker Dockerfile",
        ),
        (
            repository_root / freeze.worker.runtime_lock_path,
            freeze.worker.runtime_lock_sha256,
            "worker runtime lock",
        ),
    )
    for path, expected, label in checks:
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{label} differs from the frozen SHA-256")
    if freeze.worker.package_lock_differences != 0:
        raise ValueError("frozen worker environment contains package lock differences")
    return freeze


class CandidateOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str
    workspace: str
    result: ResultOutcome
    comparison_to_baseline: ComparisonResult


class FoldOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    repeat: int
    fold: int
    score: float
    fit_seconds: float
    predict_seconds: float
    train_rows: int
    test_rows: int


class ResultOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    model_family: str
    metric: str
    higher_is_better: bool
    fold_results: tuple[FoldOutcome, ...]
    mean_score: float
    std_score: float


CandidateOutcome.model_rebuild()


class TaskBenchmark(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    suite: str
    benchmark_split: str
    protocol_sha256: str
    metric: str
    higher_is_better: bool
    dummy_workspace: str
    baseline_workspace: str
    dummy_result: ResultOutcome
    baseline_result: ResultOutcome
    candidates: tuple[CandidateOutcome, ...]
    champion_family: str
    champion_workspace: str
    champion_score: float
    normalized_improvement: float
    elapsed_seconds: float


class BenchmarkFailure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    suite: str
    error_type: str
    message: str


class BenchmarkSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol: BenchmarkProtocol
    protocol_sha256: str
    requested_tasks: int
    completed_tasks: int
    failures: tuple[BenchmarkFailure, ...]
    tasks: tuple[TaskBenchmark, ...]
    median_normalized_improvement: float
    bootstrap_confidence_low: float
    bootstrap_confidence_high: float
    improved_task_fraction: float
    total_elapsed_seconds: float


class BenchmarkEvidenceVerification(BaseModel):
    """Independent verification of a persisted benchmark evidence bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    protocol_id: str
    partition: Literal["development", "locked"]
    protocol_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    summary_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_tasks: int
    verified_tasks: int
    verified_workspaces: int
    verified_artifacts: int
    median_normalized_improvement: float
    bootstrap_confidence_low: float
    bootstrap_confidence_high: float
    improved_task_fraction: float
    task_summaries_match: Literal[True]
    aggregate_statistics_match: Literal[True]
    workspace_hashes_verified: Literal[True]
    passed: Literal[True]


class BenchmarkReplayOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    champion_family: str
    replay: ReplayRecord


class BenchmarkReplaySummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    protocol_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    requested_tasks: int
    completed_replays: int
    agreements: int
    agreement_rate: float
    required_agreement_rate: float
    outcomes: tuple[BenchmarkReplayOutcome, ...]
    passed: bool


def verify_benchmark_evidence(
    output_root: Path,
    *,
    manifest: DatasetManifest,
) -> BenchmarkEvidenceVerification:
    """Verify task membership, persisted summaries, aggregate math, and run digests."""

    root = output_root.resolve()
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise ValueError("benchmark summary is missing")
    summary_payload = summary_path.read_bytes()
    summary = BenchmarkSummary.model_validate_json(summary_payload)
    protocol = summary.protocol
    if summary.protocol_sha256 != protocol.sha256:
        raise ValueError("summary protocol hash does not match its protocol")
    expected_ids = {
        entry.task_id
        for entry in manifest.entries
        if entry.benchmark_split == protocol.partition
    }
    actual_ids = [task.task_id for task in summary.tasks]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("benchmark summary contains duplicate task IDs")
    if set(actual_ids) != expected_ids:
        raise ValueError("benchmark task IDs differ from the pinned manifest partition")
    if summary.requested_tasks != len(expected_ids):
        raise ValueError("requested task count differs from the pinned manifest partition")
    if summary.completed_tasks != len(summary.tasks) or summary.failures:
        raise ValueError("benchmark is incomplete or contains failures")

    engine = ExperimentEngine(root / "workspaces")
    verified_workspaces: set[str] = set()
    verified_artifacts = 0
    for task in summary.tasks:
        if task.benchmark_split != protocol.partition:
            raise ValueError(f"task {task.task_id} uses the wrong benchmark partition")
        if task.protocol_sha256 != protocol.sha256:
            raise ValueError(f"task {task.task_id} uses a different protocol hash")
        task_path = root / "tasks" / f"task-{task.task_id}.json"
        if not task_path.is_file():
            raise ValueError(f"persisted summary for task {task.task_id} is missing")
        persisted = TaskBenchmark.model_validate_json(task_path.read_text(encoding="utf-8"))
        if persisted != task:
            raise ValueError(f"persisted summary for task {task.task_id} differs from aggregate")
        workspaces = {
            task.dummy_workspace,
            task.baseline_workspace,
            task.champion_workspace,
            *(candidate.workspace for candidate in task.candidates),
        }
        for workspace in workspaces:
            if workspace in verified_workspaces:
                continue
            run = engine.verify_workspace(workspace)
            if run.task_id != task.task_id or run.status != "completed":
                raise ValueError(f"workspace {workspace} does not match its completed task")
            verified_artifacts += len(run.artifacts)
            verified_workspaces.add(workspace)

    improvements = np.asarray(
        [task.normalized_improvement for task in summary.tasks], dtype=float
    )
    generator = np.random.default_rng(protocol.seed)
    indices = generator.integers(
        0,
        len(improvements),
        size=(protocol.task_bootstrap_samples, len(improvements)),
    )
    medians = np.median(improvements[indices], axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    observed_median = float(median(improvements.tolist()))
    improved_fraction = float(np.mean(improvements > 0))
    reported = (
        summary.median_normalized_improvement,
        summary.bootstrap_confidence_low,
        summary.bootstrap_confidence_high,
        summary.improved_task_fraction,
    )
    recomputed = (observed_median, float(low), float(high), improved_fraction)
    if reported != recomputed:
        raise ValueError("persisted benchmark aggregate statistics do not reproduce exactly")

    return BenchmarkEvidenceVerification(
        protocol_id=protocol.protocol_id,
        partition=protocol.partition,
        protocol_sha256=protocol.sha256,
        summary_sha256=hashlib.sha256(summary_payload).hexdigest(),
        expected_tasks=len(expected_ids),
        verified_tasks=len(summary.tasks),
        verified_workspaces=len(verified_workspaces),
        verified_artifacts=verified_artifacts,
        median_normalized_improvement=observed_median,
        bootstrap_confidence_low=float(low),
        bootstrap_confidence_high=float(high),
        improved_task_fraction=improved_fraction,
        task_summaries_match=True,
        aggregate_statistics_match=True,
        workspace_hashes_verified=True,
        passed=True,
    )


def replay_benchmark_champions(
    output_root: Path,
    *,
    manifest: DatasetManifest,
    cache_root: Path,
    engine: IsolatedExperimentEngine,
    tolerance: float = 1e-12,
    required_agreement_rate: float = 0.95,
) -> BenchmarkReplaySummary:
    """Run or resume exact isolated replays of every persisted benchmark champion."""

    if not 0 <= required_agreement_rate <= 1:
        raise ValueError("required agreement rate must be between zero and one")
    root = output_root.resolve()
    if engine.workspace_root != (root / "workspaces").resolve():
        raise ValueError("replay engine workspace root differs from benchmark output root")
    benchmark = BenchmarkSummary.model_validate_json(
        (root / "summary.json").read_text(encoding="utf-8")
    )
    if benchmark.protocol.partition != "locked" or benchmark.failures:
        raise ValueError("champion replay requires a complete locked benchmark")
    entries = {entry.task_id: entry for entry in manifest.entries}
    outcomes: list[BenchmarkReplayOutcome] = []
    for task_result in benchmark.tasks:
        if task_result.task_id not in entries:
            raise ValueError(f"task {task_result.task_id} is absent from the manifest")
        replay_workspace = f"replays/task-{task_result.task_id}/champion"
        outcome_path = root / "replay" / "tasks" / f"task-{task_result.task_id}.json"
        replay_path = engine.workspace_root / replay_workspace / "replay.json"
        if outcome_path.is_file():
            outcome = BenchmarkReplayOutcome.model_validate_json(
                outcome_path.read_text(encoding="utf-8")
            )
        elif replay_path.is_file():
            engine.verify_workspace(task_result.champion_workspace)
            engine.verify_workspace(replay_workspace)
            replay = ReplayRecord.model_validate_json(replay_path.read_text(encoding="utf-8"))
            outcome = BenchmarkReplayOutcome(
                task_id=task_result.task_id,
                champion_family=task_result.champion_family,
                replay=replay,
            )
            _write_json(outcome_path, outcome.model_dump(mode="json"))
        else:
            task = load_task(entries[task_result.task_id], cache_root)
            replay = engine.replay(
                task_result.champion_workspace,
                replay_workspace,
                task,
                tolerance=tolerance,
                max_splits=benchmark.protocol.max_splits,
            )
            outcome = BenchmarkReplayOutcome(
                task_id=task_result.task_id,
                champion_family=task_result.champion_family,
                replay=replay,
            )
            _write_json(outcome_path, outcome.model_dump(mode="json"))
        if (
            outcome.task_id != task_result.task_id
            or outcome.champion_family != task_result.champion_family
            or outcome.replay.source_workspace != task_result.champion_workspace
            or outcome.replay.replay_workspace != replay_workspace
            or outcome.replay.tolerance != tolerance
        ):
            raise ValueError(f"persisted replay for task {task_result.task_id} is inconsistent")
        engine.verify_workspace(task_result.champion_workspace)
        engine.verify_workspace(replay_workspace)
        outcomes.append(outcome)
    agreements = sum(outcome.replay.agreement for outcome in outcomes)
    agreement_rate = agreements / len(outcomes) if outcomes else 0.0
    result = BenchmarkReplaySummary(
        protocol_sha256=benchmark.protocol_sha256,
        requested_tasks=len(benchmark.tasks),
        completed_replays=len(outcomes),
        agreements=agreements,
        agreement_rate=agreement_rate,
        required_agreement_rate=required_agreement_rate,
        outcomes=tuple(outcomes),
        passed=(
            len(outcomes) == len(benchmark.tasks)
            and agreement_rate >= required_agreement_rate
        ),
    )
    _write_json(root / "replay" / "summary.json", result.model_dump(mode="json"))
    return result


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.replace(path)


def _dataset_ref(entry: ManifestEntry) -> DatasetRef:
    return DatasetRef(
        suite=entry.suite,  # type: ignore[arg-type]
        task_id=entry.task_id,
        dataset_id=entry.dataset_id,
        dataset_version=entry.dataset_version,
        target=entry.target,
        task_type=entry.task_type,
        sha256=entry.source_sha256,
    )


def _metric(task_type: TaskType) -> str:
    if task_type == TaskType.BINARY:
        return "roc_auc"
    if task_type == TaskType.MULTICLASS:
        return "log_loss"
    return "rmse"


def _result_payload(result: BaselineResult) -> ResultOutcome:
    return ResultOutcome.model_validate(asdict(result))


class BenchmarkRunner:
    def __init__(
        self,
        *,
        manifest: DatasetManifest,
        cache_root: Path,
        output_root: Path,
        protocol: BenchmarkProtocol,
        engine: ExperimentEngine | IsolatedExperimentEngine | None = None,
    ) -> None:
        self.manifest = manifest
        self.cache_root = cache_root
        self.output_root = output_root.resolve()
        self.protocol = protocol
        workspace_root = self.output_root / "workspaces"
        self.engine = engine or ExperimentEngine(workspace_root)
        if self.engine.workspace_root != workspace_root.resolve():
            raise ValueError("benchmark engine workspace root differs from benchmark output root")
        if protocol.partition == "locked" and not isinstance(
            self.engine, IsolatedExperimentEngine
        ):
            raise ValueError("locked benchmarks require the isolated experiment engine")

    def _load_result(self, workspace: str) -> BaselineResult:
        self.engine.verify_workspace(workspace)
        path = self.engine.workspace_root / workspace / "result.json"
        return result_from_mapping(json.loads(path.read_text(encoding="utf-8")))

    def _fixed_run(
        self, task: LoadedTask, family: Literal["dummy", "linear"], workspace: str
    ) -> BaselineResult:
        run_path = self.engine.workspace_root / workspace / "run.json"
        if run_path.is_file():
            return self._load_result(workspace)
        spec = ExperimentSpec(
            dataset=_dataset_ref(task.entry),
            primary_metric=_metric(task.entry.task_type),  # type: ignore[arg-type]
            model_family=family,
            workspace=workspace,
            resources=ExperimentResources(timeout_seconds=self.protocol.study_timeout_seconds),
        )
        self.engine.execute(spec, task, max_splits=self.protocol.max_splits)
        return self._load_result(workspace)

    def _optimized_run(
        self,
        task: LoadedTask,
        family: Literal["linear", "hist_gradient_boosting", "extra_trees"],
        workspace: str,
    ) -> tuple[str, BaselineResult]:
        spec = ExperimentSpec(
            dataset=_dataset_ref(task.entry),
            primary_metric=_metric(task.entry.task_type),  # type: ignore[arg-type]
            model_family=family,
            categorical_encoder="ordinal" if family == "hist_gradient_boosting" else "one_hot",
            workspace=workspace,
            resources=ExperimentResources(timeout_seconds=self.protocol.study_timeout_seconds),
        )
        study = OptunaStudyRunner(self.engine).run(
            spec,
            task,
            StudyBudget(
                max_trials=self.protocol.trials_per_family,
                timeout_seconds=self.protocol.study_timeout_seconds,
                max_splits=self.protocol.max_splits,
                seed=self.protocol.seed,
            ),
        )
        best = next(item for item in study.trials if item.number == study.best_trial)
        if best.workspace is None:
            raise RuntimeError("best optimization trial lacks a workspace reference")
        return best.workspace, self._load_result(best.workspace)

    def _run_task(self, entry: ManifestEntry) -> TaskBenchmark:
        task_summary = self.output_root / "tasks" / f"task-{entry.task_id}.json"
        if task_summary.is_file():
            result = TaskBenchmark.model_validate_json(task_summary.read_text(encoding="utf-8"))
            if result.protocol_sha256 != self.protocol.sha256:
                raise RuntimeError("persisted task result uses a different benchmark protocol")
            return result
        started = time.perf_counter()
        task = load_task(entry, self.cache_root)
        prefix = f"task-{entry.task_id}"
        dummy_workspace = f"{prefix}/dummy"
        baseline_workspace = f"{prefix}/linear"
        dummy = self._fixed_run(task, "dummy", dummy_workspace)
        baseline = self._fixed_run(task, "linear", baseline_workspace)
        outcomes: list[CandidateOutcome] = []
        eligible: list[tuple[float, str, str, BaselineResult]] = []
        for family in self.protocol.candidate_families:
            best_workspace, candidate = self._optimized_run(
                task, family, f"{prefix}/{family}-study"
            )
            comparison = compare_results(
                baseline,
                candidate,
                bootstrap_samples=self.protocol.paired_bootstrap_samples,
                seed=self.protocol.seed,
            )
            outcomes.append(
                CandidateOutcome(
                    family=family,
                    workspace=best_workspace,
                    result=_result_payload(candidate),
                    comparison_to_baseline=comparison,
                )
            )
            if comparison.decision == ComparisonDecision.CHALLENGER:
                eligible.append(
                    (
                        comparison.oriented_mean_delta,
                        family,
                        best_workspace,
                        candidate,
                    )
                )
        if eligible:
            _delta, champion_family, champion_workspace, champion = max(eligible)
        else:
            champion_family = "linear"
            champion_workspace = baseline_workspace
            champion = baseline
        baseline_gain = (
            baseline.mean_score - dummy.mean_score
            if baseline.higher_is_better
            else dummy.mean_score - baseline.mean_score
        )
        champion_gain = (
            champion.mean_score - baseline.mean_score
            if baseline.higher_is_better
            else baseline.mean_score - champion.mean_score
        )
        normalization = max(abs(baseline_gain), 1e-12)
        result = TaskBenchmark(
            task_id=entry.task_id,
            suite=entry.suite,
            benchmark_split=entry.benchmark_split,
            protocol_sha256=self.protocol.sha256,
            metric=baseline.metric,
            higher_is_better=baseline.higher_is_better,
            dummy_workspace=dummy_workspace,
            baseline_workspace=baseline_workspace,
            dummy_result=_result_payload(dummy),
            baseline_result=_result_payload(baseline),
            candidates=tuple(outcomes),
            champion_family=champion_family,
            champion_workspace=champion_workspace,
            champion_score=champion.mean_score,
            normalized_improvement=champion_gain / normalization,
            elapsed_seconds=time.perf_counter() - started,
        )
        _write_json(task_summary, result.model_dump(mode="json"))
        return result

    def run(self) -> BenchmarkSummary:
        started = time.perf_counter()
        entries = tuple(
            entry
            for entry in self.manifest.entries
            if entry.benchmark_split == self.protocol.partition
        )
        tasks: list[TaskBenchmark] = []
        failures: list[BenchmarkFailure] = []
        for entry in entries:
            try:
                tasks.append(self._run_task(entry))
            except Exception as error:
                failure = BenchmarkFailure(
                    task_id=entry.task_id,
                    suite=entry.suite,
                    error_type=type(error).__name__,
                    message=str(error),
                )
                failures.append(failure)
                _write_json(
                    self.output_root / "failures" / f"task-{entry.task_id}.json",
                    failure.model_dump(mode="json"),
                )
        improvements = np.asarray([task.normalized_improvement for task in tasks], dtype=float)
        if len(improvements):
            generator = np.random.default_rng(self.protocol.seed)
            indices = generator.integers(
                0,
                len(improvements),
                size=(self.protocol.task_bootstrap_samples, len(improvements)),
            )
            medians = np.median(improvements[indices], axis=1)
            low, high = np.quantile(medians, [0.025, 0.975])
            observed_median = median(improvements.tolist())
            improved_fraction = float(np.mean(improvements > 0))
        else:
            low = high = observed_median = improved_fraction = 0.0
        summary = BenchmarkSummary(
            protocol=self.protocol,
            protocol_sha256=self.protocol.sha256,
            requested_tasks=len(entries),
            completed_tasks=len(tasks),
            failures=tuple(failures),
            tasks=tuple(tasks),
            median_normalized_improvement=float(observed_median),
            bootstrap_confidence_low=float(low),
            bootstrap_confidence_high=float(high),
            improved_task_fraction=improved_fraction,
            total_elapsed_seconds=time.perf_counter() - started,
        )
        _write_json(self.output_root / "summary.json", summary.model_dump(mode="json"))
        return summary
