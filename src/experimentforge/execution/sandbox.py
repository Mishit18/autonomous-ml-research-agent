"""Fail-closed Docker boundary for untrusted experiment computation."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import ExecutionPolicyError, ExperimentEngine, RunRecord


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
    def __init__(self, policy: DockerWorkerPolicy, docker_binary: str = "docker") -> None:
        self.policy = policy
        self.docker_binary = docker_binary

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
            )
        return WorkerOutcome(
            container_name=name,
            exit_code=completed.returncode,
            timed_out=False,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


class IsolatedExperimentEngine:
    """ExperimentEngine-compatible facade that publishes only verified container output."""

    tracker = None

    def __init__(
        self,
        workspace_root: Path,
        *,
        runner: DockerWorkerRunner,
        manifest_file: Path,
        cache_root: Path,
        control_root: Path,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.manifest_file = manifest_file.resolve()
        self.cache_root = cache_root.resolve()
        self.control_root = control_root.resolve()
        self.control_root.mkdir(parents=True, exist_ok=True)
        if self.workspace_root.anchor.casefold() != self.control_root.anchor.casefold():
            raise SandboxPolicyError("control and workspace roots must share a filesystem")
        self._published = ExperimentEngine(self.workspace_root)

    def verify_workspace(self, relative: str) -> RunRecord:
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
        if parent_run_id is not None:
            raise SandboxPolicyError("isolated engine does not accept an in-process tracker parent")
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
            raise IsolatedWorkerError(outcome)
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
        return self._published.verify_workspace(spec.workspace)
