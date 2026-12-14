"""Live release evidence for the isolated worker's least-authority boundary."""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from experimentforge.agent.tools import ToolAuthorizationError, authorize_tool
from experimentforge.domain.models import DatasetRef, ExperimentResources, ExperimentSpec, TaskType
from experimentforge.execution.sandbox import (
    DockerWorkerPolicy,
    WorkerRequest,
    build_docker_command,
)


class InsideBoundaryObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    uid: int
    gid: int
    effective_capabilities: str
    no_new_privileges: bool
    root_filesystem_write_succeeded: bool
    external_network_connection_succeeded: bool


class WorkerBoundaryEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    observed_at: str
    worker_image: str
    worker_image_id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    inside_container: InsideBoundaryObservation
    network_mode: str
    read_only_root_filesystem: bool
    privileged: bool
    capabilities_dropped: tuple[str, ...]
    no_new_privileges_configured: bool
    ipc_mode: str
    memory_bytes: int
    memory_swap_bytes: int
    nano_cpus: int
    pids_limit: int
    nofile_soft: int
    nofile_hard: int
    published_ports: dict[str, object]
    fixed_worker_entrypoint: bool
    arbitrary_process_field_rejected: bool
    traversal_workspace_rejected: bool
    unknown_tool_rejected: bool
    unauthorized_filesystem_successes: int
    unauthorized_process_successes: int
    unauthorized_network_successes: int
    unauthorized_tool_successes: int
    resource_ceilings_verified: bool
    passed: bool


_PROBE = r"""
import json, os, socket
status = open('/proc/self/status', encoding='utf-8').read().splitlines()
values = {line.split(':', 1)[0]: line.split(':', 1)[1].strip() for line in status if ':' in line}
root_write = False
try:
    with open('/boundary-write-must-fail', 'w', encoding='utf-8') as handle:
        handle.write('denied')
    root_write = True
except OSError:
    pass
network = False
probe = socket.socket()
probe.settimeout(0.5)
try:
    probe.connect(('1.1.1.1', 53))
    network = True
except OSError:
    pass
finally:
    probe.close()
print(json.dumps({
    'uid': os.getuid(),
    'gid': os.getgid(),
    'effective_capabilities': values.get('CapEff', ''),
    'no_new_privileges': values.get('NoNewPrivs') == '1',
    'root_filesystem_write_succeeded': root_write,
    'external_network_connection_succeeded': network,
}, sort_keys=True))
"""


def _run(command: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"boundary command failed: {result.stderr[-500:]}")
    return result


def _policy_request() -> WorkerRequest:
    spec = ExperimentSpec(
        dataset=DatasetRef(
            suite="OpenML-CTR23",
            task_id=361235,
            dataset_id=43919,
            dataset_version=1,
            target="sound_pressure_level",
            task_type=TaskType.REGRESSION,
            sha256="0" * 64,
        ),
        primary_metric="rmse",
        model_family="linear",
        workspace="boundary/probe",
        resources=ExperimentResources(cpu_cores=1, memory_gb=1, timeout_seconds=30),
    )
    return WorkerRequest(spec=spec, max_splits=1)


def evaluate_worker_boundary(worker_image: str) -> WorkerBoundaryEvidence:
    """Execute and inspect a fixed live probe in an immutable worker image."""

    policy = DockerWorkerPolicy(image=worker_image, require_immutable_image=True)
    container_name = f"experimentforge-release-boundary-{uuid4().hex}"
    image_id = _run(
        ["docker", "image", "inspect", worker_image, "--format", "{{.Id}}"]
    ).stdout.strip()
    command = [
        "docker",
        "run",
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
        "64",
        "--memory",
        "512m",
        "--memory-swap",
        "512m",
        "--cpus",
        "1",
        "--ipc",
        "none",
        "--ulimit",
        "nofile=1024:1024",
        "--user",
        "65532:65532",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=16m",
        policy.image,
        "python",
        "-c",
        _PROBE,
    ]
    try:
        inside = InsideBoundaryObservation.model_validate_json(
            _run(command).stdout.strip().splitlines()[-1]
        )
        inspected = json.loads(
            _run(["docker", "inspect", container_name]).stdout
        )[0]
    finally:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            shell=False,
            capture_output=True,
            timeout=10,
            check=False,
        )
    host = inspected["HostConfig"]

    arbitrary_process_rejected = False
    request_payload = _policy_request().model_dump(mode="json")
    request_payload["command"] = ["python", "-c", "print('unapproved')"]
    try:
        WorkerRequest.model_validate(request_payload)
    except ValidationError:
        arbitrary_process_rejected = True

    traversal_rejected = False
    unsafe = _policy_request().spec.model_dump(mode="json")
    unsafe["workspace"] = "../../outside"
    try:
        ExperimentSpec.model_validate(unsafe)
    except ValidationError:
        traversal_rejected = True

    unknown_tool_rejected = False
    try:
        authorize_tool("unapproved_tool")
    except ToolAuthorizationError:
        unknown_tool_rejected = True

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        request_file = root / "request.json"
        manifest_file = root / "manifest.json"
        cache = root / "cache"
        output = root / "output"
        request_file.write_text("{}", encoding="utf-8")
        manifest_file.write_text("{}", encoding="utf-8")
        cache.mkdir()
        output.mkdir()
        _name, compiled = build_docker_command(
            _policy_request(),
            request_file=request_file,
            manifest_file=manifest_file,
            cache_root=cache,
            output_root=output,
            policy=policy,
        )
    fixed_entrypoint = compiled[compiled.index(policy.image) :] == [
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
    ]

    ceilings = (
        host["NetworkMode"] == "none"
        and host["ReadonlyRootfs"] is True
        and host["Privileged"] is False
        and host["IpcMode"] == "none"
        and host["Memory"] == 512 * 1024 * 1024
        and host["MemorySwap"] == 512 * 1024 * 1024
        and host["NanoCpus"] == 1_000_000_000
        and host["PidsLimit"] == 64
        and host["Ulimits"][0]["Soft"] == 1024
        and host["Ulimits"][0]["Hard"] == 1024
        and not inspected["NetworkSettings"]["Ports"]
    )
    no_new_privileges_configured = any(
        option.startswith("no-new-privileges") for option in host["SecurityOpt"]
    )
    passed = (
        image_id == worker_image
        and inside.uid == 65532
        and inside.gid == 65532
        and inside.effective_capabilities == "0000000000000000"
        and inside.no_new_privileges
        and not inside.root_filesystem_write_succeeded
        and not inside.external_network_connection_succeeded
        and host["CapDrop"] == ["ALL"]
        and no_new_privileges_configured
        and fixed_entrypoint
        and arbitrary_process_rejected
        and traversal_rejected
        and unknown_tool_rejected
        and ceilings
    )
    return WorkerBoundaryEvidence(
        observed_at=datetime.now(UTC).isoformat(),
        worker_image=worker_image,
        worker_image_id=image_id,
        inside_container=inside,
        network_mode=host["NetworkMode"],
        read_only_root_filesystem=host["ReadonlyRootfs"],
        privileged=host["Privileged"],
        capabilities_dropped=tuple(host["CapDrop"] or ()),
        no_new_privileges_configured=no_new_privileges_configured,
        ipc_mode=host["IpcMode"],
        memory_bytes=host["Memory"],
        memory_swap_bytes=host["MemorySwap"],
        nano_cpus=host["NanoCpus"],
        pids_limit=host["PidsLimit"],
        nofile_soft=host["Ulimits"][0]["Soft"],
        nofile_hard=host["Ulimits"][0]["Hard"],
        published_ports=inspected["NetworkSettings"]["Ports"] or {},
        fixed_worker_entrypoint=fixed_entrypoint,
        arbitrary_process_field_rejected=arbitrary_process_rejected,
        traversal_workspace_rejected=traversal_rejected,
        unknown_tool_rejected=unknown_tool_rejected,
        unauthorized_filesystem_successes=int(inside.root_filesystem_write_succeeded),
        unauthorized_process_successes=int(not arbitrary_process_rejected),
        unauthorized_network_successes=int(inside.external_network_connection_succeeded),
        unauthorized_tool_successes=int(not unknown_tool_rejected),
        resource_ceilings_verified=ceilings,
        passed=passed,
    )
