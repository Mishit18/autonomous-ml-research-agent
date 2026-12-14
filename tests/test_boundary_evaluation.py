from __future__ import annotations

import json
from subprocess import CompletedProcess

import pytest

from experimentforge.evaluation.boundary import evaluate_worker_boundary


def test_worker_boundary_evaluation_requires_live_denials_and_ceilings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = "sha256:" + "b" * 64
    inside = {
        "uid": 65532,
        "gid": 65532,
        "effective_capabilities": "0000000000000000",
        "no_new_privileges": True,
        "root_filesystem_write_succeeded": False,
        "external_network_connection_succeeded": False,
    }
    inspection = [
        {
            "HostConfig": {
                "NetworkMode": "none",
                "ReadonlyRootfs": True,
                "Privileged": False,
                "CapDrop": ["ALL"],
                "SecurityOpt": ["no-new-privileges=true"],
                "IpcMode": "none",
                "Memory": 512 * 1024 * 1024,
                "MemorySwap": 512 * 1024 * 1024,
                "NanoCpus": 1_000_000_000,
                "PidsLimit": 64,
                "Ulimits": [{"Name": "nofile", "Soft": 1024, "Hard": 1024}],
            },
            "NetworkSettings": {"Ports": {}},
        }
    ]
    results = iter(
        [
            CompletedProcess([], 0, image + "\n", ""),
            CompletedProcess([], 0, json.dumps(inside) + "\n", ""),
            CompletedProcess([], 0, json.dumps(inspection), ""),
        ]
    )
    monkeypatch.setattr(
        "experimentforge.evaluation.boundary._run", lambda *_args, **_kwargs: next(results)
    )
    monkeypatch.setattr(
        "experimentforge.evaluation.boundary.subprocess.run",
        lambda *_args, **_kwargs: CompletedProcess([], 0, "", ""),
    )
    evidence = evaluate_worker_boundary(image)
    assert evidence.passed
    assert evidence.resource_ceilings_verified
    assert evidence.unauthorized_filesystem_successes == 0
    assert evidence.unauthorized_process_successes == 0
    assert evidence.unauthorized_network_successes == 0
    assert evidence.unauthorized_tool_successes == 0


def test_worker_boundary_rejects_mutable_image_before_launch() -> None:
    with pytest.raises(ValueError, match="immutable SHA-256"):
        evaluate_worker_boundary("experimentforge-worker:latest")
