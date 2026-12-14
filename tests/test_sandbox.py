import time
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import Mock

import pytest

from experimentforge.domain.models import DatasetRef, ExperimentResources, ExperimentSpec, TaskType
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import (
    ContainerUtilization,
    DockerWorkerPolicy,
    DockerWorkerRunner,
    IsolatedExperimentEngine,
    IsolatedWorkerError,
    SandboxPolicyError,
    WorkerOutcome,
    WorkerRequest,
    _docker_size_bytes,
    _sample_container_utilization,
    build_docker_command,
)
from tests.test_execution_engine import loaded_task, specification


def request(timeout: int = 10) -> WorkerRequest:
    return WorkerRequest(
        spec=ExperimentSpec(
            dataset=DatasetRef(
                suite="OpenML-CC18",
                task_id=1,
                dataset_id=2,
                dataset_version=1,
                target="class",
                task_type=TaskType.BINARY,
                sha256="a" * 64,
            ),
            primary_metric="roc_auc",
            model_family="linear",
            workspace="run",
            resources=ExperimentResources(cpu_cores=2, memory_gb=3, timeout_seconds=timeout),
        ),
        max_splits=1,
    )


def paths(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    request_file = tmp_path / "request.json"
    manifest = tmp_path / "manifest.json"
    request_file.write_text("{}")
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    cache.mkdir()
    output.mkdir()
    return request_file, manifest, cache, output


def test_compiled_container_is_networkless_nonroot_and_bounded(tmp_path: Path) -> None:
    request_file, manifest, cache, output = paths(tmp_path)
    name, command = build_docker_command(
        request(),
        request_file=request_file,
        manifest_file=manifest,
        cache_root=cache,
        output_root=output,
        policy=DockerWorkerPolicy(image="worker@sha256:" + "b" * 64),
    )
    assert name.startswith("experimentforge-")
    assert command[:2] == ["docker", "run"]
    for required in (
        "none",
        "--read-only",
        "ALL",
        "no-new-privileges:true",
        "65532:65532",
        "3g",
        "2",
        "nofile=1024:1024",
        "HOME=/tmp",
    ):
        assert required in command
    assert not any("/var/run/docker.sock" in argument for argument in command)
    assert any("dst=/data/cache,readonly" in argument for argument in command)


def test_gpu_request_exposes_only_first_device(tmp_path: Path) -> None:
    request_file, manifest, cache, output = paths(tmp_path)
    gpu_request = request().model_copy(
        update={"spec": request().spec.model_copy(update={"model_family": "mlp", "use_gpu": True})}
    )
    _name, command = build_docker_command(
        gpu_request,
        request_file=request_file,
        manifest_file=manifest,
        cache_root=cache,
        output_root=output,
        policy=DockerWorkerPolicy(),
    )
    assert command[command.index("--gpus") + 1] == "device=0"


def test_policy_rejects_injection_and_nonempty_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DockerWorkerPolicy(image="worker; touch escaped")
    request_file, manifest, cache, output = paths(tmp_path)
    (output / "existing").write_text("no overwrite")
    with pytest.raises(SandboxPolicyError, match="must be empty"):
        build_docker_command(
            request(),
            request_file=request_file,
            manifest_file=manifest,
            cache_root=cache,
            output_root=output,
            policy=DockerWorkerPolicy(),
        )


def test_locked_policy_requires_immutable_image_reference() -> None:
    with pytest.raises(ValueError, match="immutable SHA-256"):
        DockerWorkerPolicy(image="experimentforge-worker:dev", require_immutable_image=True)
    image_id = "sha256:" + "b" * 64
    assert DockerWorkerPolicy(image=image_id, require_immutable_image=True).image == image_id
    repository_digest = "registry.example/worker@sha256:" + "c" * 64
    assert (
        DockerWorkerPolicy(image=repository_digest, require_immutable_image=True).image
        == repository_digest
    )


def test_runner_returns_process_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _request_file, manifest, cache, output = paths(tmp_path)
    run = Mock(return_value=CompletedProcess([], 0, "ok", ""))
    monkeypatch.setattr("experimentforge.execution.sandbox.subprocess.run", run)
    result = DockerWorkerRunner(DockerWorkerPolicy(), collect_utilization=False).run(
        request(),
        control_root=tmp_path / "control",
        manifest_file=manifest,
        cache_root=cache,
        output_root=output,
    )
    assert result.exit_code == 0
    assert result.stdout == "ok"
    assert run.call_args.kwargs["shell"] is False


def test_runner_records_peak_live_container_utilization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _request_file, manifest, cache, output = paths(tmp_path)

    def execute(*_args: object, **_kwargs: object) -> CompletedProcess[str]:
        time.sleep(0.15)
        return CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr("experimentforge.execution.sandbox.subprocess.run", execute)
    monkeypatch.setattr(
        "experimentforge.execution.sandbox._sample_container_utilization",
        lambda *_args: ContainerUtilization(cpu_percent=125.0, memory_bytes=64 * 1024**2),
    )
    result = DockerWorkerRunner(DockerWorkerPolicy()).run(
        request(),
        control_root=tmp_path / "control",
        manifest_file=manifest,
        cache_root=cache,
        output_root=output,
    )
    assert result.utilization_samples >= 1
    assert result.max_cpu_percent == 125.0
    assert result.peak_memory_bytes == 64 * 1024**2
    assert result.elapsed_seconds >= 0.1


def test_runner_kills_timed_out_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _request_file, manifest, cache, output = paths(tmp_path)
    run = Mock(side_effect=[TimeoutExpired(["docker"], 10), CompletedProcess([], 0, "", "")])
    monkeypatch.setattr("experimentforge.execution.sandbox.subprocess.run", run)
    result = DockerWorkerRunner(DockerWorkerPolicy(), collect_utilization=False).run(
        request(),
        control_root=tmp_path / "control",
        manifest_file=manifest,
        cache_root=cache,
        output_root=output,
    )
    assert result.timed_out
    assert result.exit_code == 124
    assert run.call_args_list[1].args[0][1] == "kill"


def test_docker_utilization_parser_supports_binary_and_decimal_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _docker_size_bytes("1.5 MiB") == int(1.5 * 1024**2)
    assert _docker_size_bytes("2 GB") == 2_000_000_000
    with pytest.raises(ValueError, match="unsupported Docker memory"):
        _docker_size_bytes("not-a-size")
    monkeypatch.setattr(
        "experimentforge.execution.sandbox.subprocess.run",
        Mock(
            return_value=CompletedProcess(
                [],
                0,
                '{"CPUPerc":"12.5%","MemUsage":"64MiB / 1GiB"}\n',
                "",
            )
        ),
    )
    sample = _sample_container_utilization("docker", "worker")
    assert sample is not None
    assert sample.cpu_percent == 12.5
    assert sample.memory_bytes == 64 * 1024**2


def test_docker_utilization_sampling_is_best_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "experimentforge.execution.sandbox.subprocess.run",
        Mock(return_value=CompletedProcess([], 1, "", "not running")),
    )
    assert _sample_container_utilization("docker", "missing") is None


def test_isolated_engine_publishes_only_verified_worker_output(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)

    def run_worker(worker_request: WorkerRequest, **kwargs: object) -> WorkerOutcome:
        output_root = kwargs["output_root"]
        assert isinstance(output_root, Path)
        ExperimentEngine(output_root).execute(
            worker_request.spec,
            loaded_task(),
            max_splits=worker_request.max_splits,
        )
        return WorkerOutcome(
            container_name="bounded-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
        )

    runner.run.side_effect = run_worker
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
    )
    spec = specification("task/trial", "linear")
    record = engine.execute(spec, loaded_task(), max_splits=1)
    assert record.status == "completed"
    assert engine.verify_workspace("task/trial") == record
    assert (tmp_path / "published/task/trial/run.json").is_file()
    assert (tmp_path / "control/outcomes" / f"{spec.experiment_id}.json").is_file()


def test_isolated_engine_tracks_verified_output_and_backfills_after_recovery(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)

    def run_worker(worker_request: WorkerRequest, **kwargs: object) -> WorkerOutcome:
        output_root = kwargs["output_root"]
        assert isinstance(output_root, Path)
        ExperimentEngine(output_root).execute(
            worker_request.spec, loaded_task(), max_splits=worker_request.max_splits
        )
        return WorkerOutcome(
            container_name="bounded-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
        )

    runner.run.side_effect = run_worker
    tracker = Mock()
    tracker.log_completed.return_value = "tracking-run-1"
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
        tracker=tracker,
    )
    spec = specification("task/tracked", "linear")
    record = engine.execute(
        spec, loaded_task(), max_splits=1, parent_run_id="campaign-parent"
    )
    assert record.tracking_run_id == "tracking-run-1"
    assert tracker.log_completed.call_args.kwargs["parent_run_id"] == "campaign-parent"

    run_path = tmp_path / "published/task/tracked/run.json"
    payload = record.model_copy(update={"tracking_run_id": None}).model_dump_json(indent=2)
    run_path.write_text(payload + "\n", encoding="utf-8")
    recovered = engine.verify_workspace("task/tracked")
    assert recovered.tracking_run_id == "tracking-run-1"
    assert tracker.log_completed.call_count == 2


def test_isolated_engine_exact_replay_uses_worker_and_verifies_source(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)

    def run_worker(worker_request: WorkerRequest, **kwargs: object) -> WorkerOutcome:
        output_root = kwargs["output_root"]
        assert isinstance(output_root, Path)
        ExperimentEngine(output_root).execute(
            worker_request.spec,
            loaded_task(),
            max_splits=worker_request.max_splits,
        )
        return WorkerOutcome(
            container_name="bounded-worker",
            exit_code=0,
            timed_out=False,
            stdout="ok",
            stderr="",
        )

    runner.run.side_effect = run_worker
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
    )
    engine.execute(specification("source", "linear"), loaded_task(), max_splits=1)
    replay = engine.replay("source", "replay", loaded_task(), max_splits=1)
    assert replay.agreement
    assert replay.max_absolute_delta == 0.0
    assert replay.source_experiment_id != replay.replay_experiment_id
    assert (tmp_path / "published/replay/replay.json").is_file()
    assert runner.run.call_count == 2


def test_isolated_engine_never_publishes_timed_out_output(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)
    runner.run.return_value = WorkerOutcome(
        container_name="bounded-worker",
        exit_code=124,
        timed_out=True,
        stdout="",
        stderr="deadline exceeded",
    )
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
    )
    spec = specification("task/trial", "linear")
    with pytest.raises(IsolatedWorkerError, match="timed out"):
        engine.execute(spec, loaded_task(), max_splits=1)
    assert not (tmp_path / "published/task/trial").exists()
    outcome = tmp_path / "control/outcomes" / f"{spec.experiment_id}.json"
    assert WorkerOutcome.model_validate_json(outcome.read_text()).timed_out


def test_isolated_engine_tracks_worker_failure_without_masking_it(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)
    runner.run.return_value = WorkerOutcome(
        container_name="bounded-worker",
        exit_code=124,
        timed_out=True,
        stdout="",
        stderr="deadline exceeded",
    )
    tracker = Mock()
    tracker.log_failed.return_value = "failed-run"
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
        tracker=tracker,
    )
    spec = specification("task/failed", "linear")
    with pytest.raises(IsolatedWorkerError):
        engine.execute(spec, loaded_task(), parent_run_id="campaign-parent")
    assert tracker.log_failed.call_count == 1
    assert tracker.log_failed.call_args.kwargs["parent_run_id"] == "campaign-parent"

    second = specification("task/tracking-fails", "linear")
    tracker.log_failed.side_effect = RuntimeError("tracker unavailable")
    with pytest.raises(IsolatedWorkerError):
        engine.execute(second, loaded_task())
    tracking_failure = tmp_path / "control/tracking-failures" / f"{second.experiment_id}.json"
    assert "tracker unavailable" in tracking_failure.read_text(encoding="utf-8")


def test_isolated_engine_rejects_unverified_success_output(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    runner = Mock(spec=DockerWorkerRunner)
    runner.run.return_value = WorkerOutcome(
        container_name="bounded-worker",
        exit_code=0,
        timed_out=False,
        stdout="claimed success",
        stderr="",
    )
    engine = IsolatedExperimentEngine(
        tmp_path / "published",
        runner=runner,
        manifest_file=manifest,
        cache_root=cache,
        control_root=tmp_path / "control",
    )
    with pytest.raises(Exception, match=r"workspace is outside|manifest is missing"):
        engine.execute(specification("task/trial", "linear"), loaded_task(), max_splits=1)
    assert not (tmp_path / "published/task/trial").exists()
