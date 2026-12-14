"""Fail-closed Docker boundary for untrusted experiment computation."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import (
    ExecutionPolicyError,
    ExperimentEngine,
    ReplayRecord,
    RunRecord,
    _atomic_write,
    _canonical_json,
)
from experimentforge.tracking.base import RunTracker


class SandboxPolicyError(RuntimeError):
    """Raised when an isolated worker cannot be launched safely."""


class IsolatedWorkerError(RuntimeError):
    """Raised when a bounded worker does not produce a verified completed run."""

    def __init__(self, outcome: WorkerOutcome) -> None:
        self.outcome = outcome
        reason = "timed out" if outcome.timed_out else f"exited {outcome.exit_code}"
        super().__init__(f"isolated worker {reason}: {outcome.stderr[-500:]}")


class WorkerRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    spec: ExperimentSpec
    max_splits: Annotated[int | None, Field(default=None, ge=1)]


class DockerWorkerPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    image: str = "experimentforge-worker:dev"
    require_immutable_image: bool = False
    pids_limit: Annotated[int, Field(ge=32, le=1_024)] = 256
    tmpfs_mb: Annotated[int, Field(ge=16, le=1_024)] = 64

    @field_validator("image")
    @classmethod
    def validate_image(cls, value: str) -> str:
        if not value or any(character.isspace() for character in value):
            raise ValueError("worker image must be one nonempty Docker reference")
        if any(character in value for character in ";|&`$<>"):
            raise ValueError("worker image contains forbidden shell metacharacters")
        return value

    @model_validator(mode="after")
    def validate_immutable_image(self) -> DockerWorkerPolicy:
        immutable = re.fullmatch(r"sha256:[a-f0-9]{64}", self.image) or re.fullmatch(
            r"[^@\s]+@sha256:[a-f0-9]{64}", self.image
        )
        if self.require_immutable_image and immutable is None:
            raise ValueError("locked worker image must use an immutable SHA-256 reference")
        return self


class WorkerOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    container_name: str
    exit_code: int
    timed_out: bool
    stdout: str
    stderr: str
    elapsed_seconds: float = 0.0
    utilization_samples: int = 0
    max_cpu_percent: float = 0.0
    peak_memory_bytes: int = 0


class ContainerUtilization(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_percent: float
    memory_bytes: int


def _docker_size_bytes(value: str) -> int:
    match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?i?B)\s*", value)
    if match is None:
        raise ValueError(f"unsupported Docker memory size: {value}")
    amount = float(match.group(1))
    unit = match.group(2)
    powers = {
        "B": 0,
        "KB": 1,
        "KiB": 1,
        "MB": 2,
        "MiB": 2,
        "GB": 3,
        "GiB": 3,
        "TB": 4,
        "TiB": 4,
        "PB": 5,
        "PiB": 5,
    }
    base = 1024 if "iB" in unit else 1000
    return int(amount * base ** powers[unit])


def _sample_container_utilization(
    docker_binary: str, container_name: str
) -> ContainerUtilization | None:
    """Return one non-blocking best-effort sample; telemetry never controls execution."""
    try:
        completed = subprocess.run(
            [
                docker_binary,
                "stats",
                "--no-stream",
                "--format",
                "{{json .}}",
                container_name,
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return None
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        cpu = float(str(payload["CPUPerc"]).strip().removesuffix("%"))
        memory_used = str(payload["MemUsage"]).split("/", maxsplit=1)[0]
        return ContainerUtilization(
            cpu_percent=cpu,
            memory_bytes=_docker_size_bytes(memory_used),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        return None


def _absolute_directory(path: Path, *, writable: bool) -> Path:
    resolved = path.resolve()
    if not resolved.is_dir():
        raise SandboxPolicyError(f"required directory does not exist: {resolved}")
    if writable and any(resolved.iterdir()):
        raise SandboxPolicyError(f"output root must be empty: {resolved}")
    return resolved


def build_docker_command(
    request: WorkerRequest,
    *,
    request_file: Path,
    manifest_file: Path,
    cache_root: Path,
    output_root: Path,
    policy: DockerWorkerPolicy,
    docker_binary: str = "docker",
) -> tuple[str, list[str]]:
    """Compile a typed request into an argv list; never into a shell string."""
    request_path = request_file.resolve()
    manifest_path = manifest_file.resolve()
    if not request_path.is_file() or not manifest_path.is_file():
        raise SandboxPolicyError("request and manifest must be existing regular files")
    cache = _absolute_directory(cache_root, writable=False)
    output = _absolute_directory(output_root, writable=True)
    container_name = f"experimentforge-{request.spec.experiment_id.hex}"
    resources = request.spec.resources
    command = [
        docker_binary,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        str(policy.pids_limit),
        "--memory",
        f"{resources.memory_gb}g",
        "--memory-swap",
        f"{resources.memory_gb}g",
        "--cpus",
        str(resources.cpu_cores),
        "--ipc",
        "none",
        "--ulimit",
        "nofile=1024:1024",
        "--stop-timeout",
        "1",
        "--user",
        "65532:65532",
        "--env",
        "HOME=/tmp",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={policy.tmpfs_mb}m",
        "--mount",
        f"type=bind,src={request_path},dst=/request/request.json,readonly",
        "--mount",
        f"type=bind,src={manifest_path},dst=/data/manifest.json,readonly",
        "--mount",
        f"type=bind,src={cache},dst=/data/cache,readonly",
        "--mount",
        f"type=bind,src={output},dst=/output",
    ]
    if request.spec.use_gpu:
        command.extend(["--gpus", "device=0"])
    command.extend([
        policy.image,
        "python",
        "-m",
        "experimentforge.execution.worker",
        "--request",
        "/request/request.json",
        "--manifest",
        "/data/manifest.json",
        "--cache",
        "/data/cache",
        "--output",
        "/output",
    ])
    return container_name, command


class DockerWorkerRunner:
    def __init__(
        self,
        policy: DockerWorkerPolicy,
        docker_binary: str = "docker",
        *,
        collect_utilization: bool = True,
    ) -> None:
        self.policy = policy
        self.docker_binary = docker_binary
        self.collect_utilization = collect_utilization

    def run(
        self,
        request: WorkerRequest,
        *,
        control_root: Path,
        manifest_file: Path,
        cache_root: Path,
        output_root: Path,
    ) -> WorkerOutcome:
        control = control_root.resolve()
        control.mkdir(parents=True, exist_ok=True)
        request_file = control / f"{request.spec.experiment_id}.json"
        request_file.write_text(request.model_dump_json(indent=2) + "\n", encoding="utf-8")
        name, command = build_docker_command(
            request,
            request_file=request_file,
            manifest_file=manifest_file,
            cache_root=cache_root,
            output_root=output_root,
            policy=self.policy,
            docker_binary=self.docker_binary,
        )
        started = time.perf_counter()
        samples: list[ContainerUtilization] = []
        stopped = threading.Event()

        def monitor() -> None:
            while not stopped.is_set():
                sample = _sample_container_utilization(self.docker_binary, name)
                if sample is not None:
                    samples.append(sample)
                stopped.wait(0.1)

        monitoring = (
            threading.Thread(target=monitor, name=f"{name}-telemetry", daemon=True)
            if self.collect_utilization
            else None
        )
        if monitoring is not None:
            monitoring.start()
        try:
            completed = subprocess.run(
                command,
                shell=False,
                capture_output=True,
                text=True,
                timeout=request.spec.resources.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            subprocess.run(
                [self.docker_binary, "kill", name],
                shell=False,
                capture_output=True,
                timeout=10,
                check=False,
            )
            return WorkerOutcome(
                container_name=name,
                exit_code=124,
                timed_out=True,
                stdout=str(error.stdout or ""),
                stderr=str(error.stderr or ""),
                elapsed_seconds=time.perf_counter() - started,
                utilization_samples=len(samples),
                max_cpu_percent=max((item.cpu_percent for item in samples), default=0.0),
                peak_memory_bytes=max((item.memory_bytes for item in samples), default=0),
            )
        finally:
            stopped.set()
            if monitoring is not None:
                monitoring.join(timeout=3)
        return WorkerOutcome(
            container_name=name,
            exit_code=completed.returncode,
            timed_out=False,
            stdout=completed.stdout,
            stderr=completed.stderr,
            elapsed_seconds=time.perf_counter() - started,
            utilization_samples=len(samples),
            max_cpu_percent=max((item.cpu_percent for item in samples), default=0.0),
            peak_memory_bytes=max((item.memory_bytes for item in samples), default=0),
        )


class IsolatedExperimentEngine:
    """ExperimentEngine-compatible facade that publishes only verified container output."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        runner: DockerWorkerRunner,
        manifest_file: Path,
        cache_root: Path,
        control_root: Path,
        tracker: RunTracker | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.manifest_file = manifest_file.resolve()
        self.cache_root = cache_root.resolve()
        self.control_root = control_root.resolve()
        self.tracker = tracker
        self.control_root.mkdir(parents=True, exist_ok=True)
        if self.workspace_root.anchor.casefold() != self.control_root.anchor.casefold():
            raise SandboxPolicyError("control and workspace roots must share a filesystem")
        self._published = ExperimentEngine(self.workspace_root)

    def verify_workspace(self, relative: str) -> RunRecord:
        record = self._published.verify_workspace(relative)
        if self.tracker is None or record.tracking_run_id is not None:
            return record
        workspace = (self.workspace_root / relative).resolve()
        spec = ExperimentSpec.model_validate_json(
            (workspace / "spec.json").read_text(encoding="utf-8")
        )
        tracking_run_id = self.tracker.log_completed(spec, record, workspace)
        tracked = record.model_copy(update={"tracking_run_id": tracking_run_id})
        _atomic_write(workspace / "run.json", _canonical_json(tracked.model_dump(mode="json")))
        return self._published.verify_workspace(relative)

    def execute(
        self,
        spec: ExperimentSpec,
        task: object,
        *,
        max_splits: int | None = None,
        parent_run_id: str | None = None,
    ) -> RunRecord:
        del task
        destination = (self.workspace_root / spec.workspace).resolve()
        if not destination.is_relative_to(self.workspace_root):
            raise ExecutionPolicyError("resolved workspace escapes the configured root")
        if destination.exists():
            raise ExecutionPolicyError("experiment workspace already exists")
        staging = self.control_root / "outputs" / spec.experiment_id.hex
        staging.mkdir(parents=True, exist_ok=False)
        outcome = self.runner.run(
            WorkerRequest(spec=spec, max_splits=max_splits),
            control_root=self.control_root / "requests",
            manifest_file=self.manifest_file,
            cache_root=self.cache_root,
            output_root=staging,
        )
        outcome_path = self.control_root / "outcomes" / f"{spec.experiment_id}.json"
        outcome_path.parent.mkdir(parents=True, exist_ok=True)
        outcome_path.write_text(outcome.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if outcome.exit_code != 0 or outcome.timed_out:
            error = IsolatedWorkerError(outcome)
            if self.tracker is not None:
                failure_workspace = (staging / spec.workspace).resolve()
                if not failure_workspace.is_dir():
                    failure_workspace = staging
                try:
                    self.tracker.log_failed(
                        spec, error, failure_workspace, parent_run_id=parent_run_id
                    )
                except Exception as tracking_error:
                    tracking_failure = self.control_root / "tracking-failures" / (
                        f"{spec.experiment_id}.json"
                    )
                    _atomic_write(
                        tracking_failure,
                        _canonical_json(
                            {
                                "error_type": type(tracking_error).__name__,
                                "message": str(tracking_error),
                            }
                        ),
                    )
            raise error
        staged_engine = ExperimentEngine(staging)
        staged_engine.verify_workspace(spec.workspace)
        source = (staging / spec.workspace).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
        current = source.parent
        while current != staging.parent:
            try:
                current.rmdir()
            except OSError:
                break
            if current == staging:
                break
            current = current.parent
        record = self._published.verify_workspace(spec.workspace)
        if self.tracker is None:
            return record
        tracking_run_id = self.tracker.log_completed(
            spec, record, destination, parent_run_id=parent_run_id
        )
        tracked = record.model_copy(update={"tracking_run_id": tracking_run_id})
        _atomic_write(destination / "run.json", _canonical_json(tracked.model_dump(mode="json")))
        return self._published.verify_workspace(spec.workspace)

    def replay(
        self,
        source_workspace: str,
        replay_workspace: str,
        task: object,
        *,
        tolerance: float = 1e-12,
        max_splits: int | None = None,
    ) -> ReplayRecord:
        """Hash-verify and replay a source run through the isolated worker."""
        if tolerance < 0:
            raise ValueError("replay tolerance cannot be negative")
        source = (self.workspace_root / source_workspace).resolve()
        source_run = self.verify_workspace(source_workspace)
        source_spec = ExperimentSpec.model_validate_json(
            (source / "spec.json").read_text(encoding="utf-8")
        )
        replay_spec = source_spec.model_copy(
            update={"experiment_id": uuid4(), "workspace": replay_workspace}
        )
        effective_max_splits = max_splits if max_splits is not None else source_run.max_splits
        replay_run = self.execute(replay_spec, task, max_splits=effective_max_splits)
        source_result = json.loads((source / "result.json").read_text(encoding="utf-8"))
        replay_directory = (self.workspace_root / replay_workspace).resolve()
        replay_result = json.loads(
            (replay_directory / "result.json").read_text(encoding="utf-8")
        )
        source_folds = source_result["fold_results"]
        replay_folds = replay_result["fold_results"]
        source_keys = [(item["repeat"], item["fold"]) for item in source_folds]
        replay_keys = [(item["repeat"], item["fold"]) for item in replay_folds]
        if source_keys != replay_keys or not source_keys:
            raise ExecutionPolicyError("replay fold identities differ from the source run")
        deltas = [
            abs(float(source_item["score"]) - float(replay_item["score"]))
            for source_item, replay_item in zip(source_folds, replay_folds, strict=True)
        ]
        record = ReplayRecord(
            source_workspace=source_workspace,
            replay_workspace=replay_workspace,
            source_experiment_id=source_run.experiment_id,
            replay_experiment_id=replay_run.experiment_id,
            metric=source_run.metric,
            fold_count=len(deltas),
            tolerance=tolerance,
            max_absolute_delta=max(deltas),
            agreement=max(deltas) <= tolerance,
            verified_source_artifacts=source_run.artifacts,
        )
        _atomic_write(
            replay_directory / "replay.json", _canonical_json(record.model_dump(mode="json"))
        )
        return record
