import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from experimentforge import api as api_module
from experimentforge.agent.runtime import ResearchRuntime
from experimentforge.api import ApiSettings, create_app
from experimentforge.data.openml import DatasetManifest
from experimentforge.execution.engine import ExperimentEngine
from tests.test_execution_engine import loaded_task


def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(
            ApiSettings(
                campaign_database=tmp_path / "campaigns.db",
                artifact_root=tmp_path / "artifacts",
            )
        )
    )


def test_health_and_campaign_lifecycle_with_sse(tmp_path: Path) -> None:
    api = client(tmp_path)
    health = api.get("/health", headers={"x-trace-id": "test-trace"})
    assert health.json()["status"] == "ok"
    assert health.json()["execution_mode"] == "semantic"
    assert health.headers["x-trace-id"] == "test-trace"
    created = api.post(
        "/campaigns",
        json={
            "task_id": 361235,
            "objective": "Improve validation performance with bounded experiments.",
            "exceptional_action": True,
        },
    )
    assert created.status_code == 201
    paused = created.json()
    assert paused["status"] == "paused"
    campaign_id = paused["campaign_id"]
    status = api.get(f"/campaigns/{campaign_id}")
    assert status.status_code == 200
    events = api.get(f"/campaigns/{campaign_id}/events")
    assert events.headers["content-type"].startswith("text/event-stream")
    assert "event: audit" in events.text
    resumed = api.post(
        f"/campaigns/{campaign_id}/resume",
        json={"approve": True, "approved_by": "api-reviewer@example.test"},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"
    assert api.post(f"/campaigns/{campaign_id}/cancel").status_code == 409


def test_api_can_run_the_real_artifact_backed_research_graph(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    monkeypatch.setattr("experimentforge.agent.runtime.load_task", lambda *_: task)  # type: ignore[attr-defined]
    artifacts = tmp_path / "artifacts"
    cache = tmp_path / "cache"
    cache.mkdir()
    runtime = ResearchRuntime(
        manifest=DatasetManifest(entries=(task.entry,)),
        cache_root=cache,
        artifact_root=artifacts,
        engine=ExperimentEngine(artifacts / "workspaces"),
        max_splits=1,
    )
    api = TestClient(
        create_app(
            ApiSettings(
                campaign_database=tmp_path / "operational.db",
                artifact_root=artifacts,
            ),
            runtime=runtime,
        )
    )
    response = api.post(
        "/campaigns",
        json={
            "task_id": task.entry.task_id,
            "objective": "Run a complete evidence-backed operational API campaign.",
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["replay_verified"] is True
    assert (artifacts / payload["report_ref"]).is_file()


def test_api_environment_factory_enables_explicit_operational_mode(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.setenv("EXPERIMENTFORGE_OPERATIONAL_ENABLED", "true")  # type: ignore[attr-defined]
    monkeypatch.setenv(  # type: ignore[attr-defined]
        "EXPERIMENTFORGE_OPERATIONAL_ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    runtime = object()
    monkeypatch.setattr(  # type: ignore[attr-defined]
        api_module, "build_operational_runtime", lambda _settings: runtime
    )
    api = TestClient(api_module.create_app_from_environment())
    assert api.get("/health").json()["execution_mode"] == "operational"


def test_missing_campaign_and_invalid_approval_return_http_errors(tmp_path: Path) -> None:
    api = client(tmp_path)
    missing = "00000000-0000-0000-0000-000000000001"
    assert api.get(f"/campaigns/{missing}").status_code == 404
    created = api.post(
        "/campaigns",
        json={
            "task_id": 1,
            "objective": "A sufficiently detailed bounded test objective.",
            "exceptional_action": True,
        },
    ).json()
    response = api.post(f"/campaigns/{created['campaign_id']}/resume", json={"approve": True})
    assert response.status_code == 409


def _result(family: str, scores: tuple[float, ...]) -> dict[str, object]:
    return {
        "task_id": 7,
        "model_family": family,
        "metric": "roc_auc",
        "higher_is_better": True,
        "fold_results": [
            {
                "repeat": 0,
                "fold": index,
                "score": score,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "train_rows": 80,
                "test_rows": 20,
            }
            for index, score in enumerate(scores)
        ],
        "mean_score": sum(scores) / len(scores),
        "std_score": 0.0,
    }


def test_comparison_endpoint_returns_statistical_decision(tmp_path: Path) -> None:
    api = client(tmp_path)
    response = api.post(
        "/comparisons",
        json={
            "baseline": _result("linear", (0.5, 0.51, 0.49)),
            "challenger": _result("extra_trees", (0.7, 0.71, 0.69)),
            "bootstrap_samples": 500,
            "practical_threshold": 0.01,
        },
    )
    assert response.status_code == 200
    assert response.json()["decision"] == "challenger"
    invalid = api.post("/comparisons", json={"baseline": {}, "challenger": {}})
    assert invalid.status_code == 422


def test_artifact_browsing_is_confined(tmp_path: Path) -> None:
    api = client(tmp_path)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "result.json").write_text(json.dumps({"score": 1}))
    (artifact_root / "second.json").write_text(json.dumps({"score": 2}))
    listing = api.get("/artifacts")
    assert listing.status_code == 200
    assert listing.json()[0]["path"] == "result.json"
    assert len(api.get("/artifacts?limit=1").json()) == 1
    assert api.get("/artifacts?limit=1001").status_code == 422
    downloaded = api.get("/artifacts/result.json")
    assert downloaded.status_code == 200
    assert json.loads(downloaded.content)["score"] == 1
    assert api.get("/artifacts/../outside.txt").status_code in {400, 404}
    assert api.get("/artifacts/missing.json").status_code == 404


def test_api_main_uses_configured_container_binding(monkeypatch: object) -> None:
    with (
        patch.dict(
            "os.environ",
            {"EXPERIMENTFORGE_API_HOST": "0.0.0.0", "EXPERIMENTFORGE_API_PORT": "9000"},
        ),
        patch("experimentforge.api.uvicorn.run") as run,
    ):
        api_module.main()
    run.assert_called_once_with(
        "experimentforge.api:app", host="0.0.0.0", port=9000, reload=False
    )


def test_metrics_use_route_templates_and_trace_ids_are_bounded(tmp_path: Path) -> None:
    api = client(tmp_path)
    missing = "00000000-0000-0000-0000-000000000001"
    response = api.get(f"/campaigns/{missing}", headers={"x-trace-id": "x" * 129})
    assert response.status_code == 404
    assert response.headers["x-trace-id"] != "x" * 129
    metrics = api.get("/metrics").text
    assert 'route="/campaigns/{campaign_id}"' in metrics
    assert missing not in metrics
    assert "experimentforge_http_request_duration_seconds" in metrics
