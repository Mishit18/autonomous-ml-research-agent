"""Compile allowlisted specifications into auditable experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from threadpoolctl import threadpool_limits

from experimentforge import __version__
from experimentforge.data.loader import LoadedTask
from experimentforge.domain.models import ExperimentSpec
from experimentforge.research.baselines import run_baseline
from experimentforge.tracking.base import RunTracker


class ExecutionPolicyError(RuntimeError):
    """Raised before execution when a specification violates a deterministic boundary."""


class ArtifactRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    sha256: str
    bytes: int


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    experiment_id: str
    status: str
    task_id: int
    model_family: str
    metric: str
    mean_score: float
    std_score: float
    fold_count: int
    tracking_run_id: str | None = None
    artifacts: tuple[ArtifactRecord, ...]


def _canonical_json(payload: object) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".artifact-")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _record(path: Path, relative_to: Path) -> ArtifactRecord:
    payload = path.read_bytes()
    return ArtifactRecord(
        path=path.relative_to(relative_to).as_posix(),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
    )


class ExperimentEngine:
    def __init__(self, workspace_root: Path, tracker: RunTracker | None = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.tracker = tracker

    def _workspace(self, relative: str) -> Path:
        destination = (self.workspace_root / relative).resolve()
        if not destination.is_relative_to(self.workspace_root):
            raise ExecutionPolicyError("resolved workspace escapes the configured root")
        if destination.exists() and any(destination.iterdir()):
            raise ExecutionPolicyError("experiment workspace already contains artifacts")
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    @staticmethod
    def _validate_task(spec: ExperimentSpec, task: LoadedTask) -> None:
        entry = task.entry
        mismatches = []
        if spec.dataset.task_id != entry.task_id:
            mismatches.append("task_id")
        if spec.dataset.dataset_id != entry.dataset_id:
            mismatches.append("dataset_id")
        if spec.dataset.dataset_version != entry.dataset_version:
            mismatches.append("dataset_version")
        if spec.dataset.target != entry.target:
            mismatches.append("target")
        if spec.dataset.task_type != entry.task_type:
            mismatches.append("task_type")
        if spec.dataset.sha256 != entry.source_sha256:
            mismatches.append("sha256")
        if mismatches:
            raise ExecutionPolicyError(f"specification does not match loaded task: {mismatches}")

    def execute(
        self,
        spec: ExperimentSpec,
        task: LoadedTask,
        *,
        max_splits: int | None = None,
        parent_run_id: str | None = None,
    ) -> RunRecord:
        self._validate_task(spec, task)
        workspace = self._workspace(spec.workspace)
        spec_payload = spec.model_dump(mode="json")
        packages = {
            name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")
        }
        if spec.model_family == "mlp":
            packages["torch"] = version("torch")
        provenance: dict[str, Any] = {
            "experimentforge_version": __version__,
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
            "dataset": {
                "task_id": task.entry.task_id,
                "source_sha256": task.entry.source_sha256,
                "split_sha256": task.entry.split_sha256,
                "schema_sha256": task.entry.schema_sha256,
            },
        }
        _atomic_write(workspace / "spec.json", _canonical_json(spec_payload))
        _atomic_write(workspace / "provenance.json", _canonical_json(provenance))
        _atomic_write(workspace / "state.json", _canonical_json({"status": "running"}))
        try:
            with threadpool_limits(limits=spec.resources.cpu_cores):
                result = run_baseline(
                    task,
                    spec.model_family,
                    seed=spec.seed,
                    max_splits=max_splits,
                    parameters=spec.model_parameters,
                    use_gpu=spec.use_gpu,
                    numeric_imputer=spec.numeric_imputer,
                    categorical_imputer=spec.categorical_imputer,
                    categorical_encoder=spec.categorical_encoder,
                    scale_numeric=spec.scale_numeric,
                )
            if result.metric != spec.primary_metric:
                raise ExecutionPolicyError(
                    f"compiled metric {result.metric} differs from requested {spec.primary_metric}"
                )
        except Exception as error:
            failure = {"error_type": type(error).__name__, "message": str(error)}
            _atomic_write(workspace / "failure.json", _canonical_json(failure))
            _atomic_write(workspace / "state.json", _canonical_json({"status": "failed"}))
            if self.tracker is not None:
                try:
                    self.tracker.log_failed(spec, error, workspace, parent_run_id)
                except Exception as tracking_error:
                    tracking_failure = {
                        "error_type": type(tracking_error).__name__,
                        "message": str(tracking_error),
                    }
                    _atomic_write(
                        workspace / "tracking-failure.json", _canonical_json(tracking_failure)
                    )
            raise
        result_payload = asdict(result)
        _atomic_write(workspace / "result.json", _canonical_json(result_payload))
        _atomic_write(workspace / "state.json", _canonical_json({"status": "completed"}))
        artifacts = tuple(
            _record(workspace / name, workspace)
            for name in (
                "spec.json",
                "provenance.json",
                "result.json",
                "state.json",
            )
        )
        record = RunRecord(
            experiment_id=str(spec.experiment_id),
            status="completed",
            task_id=task.entry.task_id,
            model_family=spec.model_family,
            metric=result.metric,
            mean_score=result.mean_score,
            std_score=result.std_score,
            fold_count=len(result.fold_results),
            artifacts=artifacts,
        )
        if self.tracker is not None:
            tracking_run_id = self.tracker.log_completed(spec, record, workspace, parent_run_id)
            record = record.model_copy(update={"tracking_run_id": tracking_run_id})
        _atomic_write(workspace / "run.json", _canonical_json(record.model_dump(mode="json")))
        return record
