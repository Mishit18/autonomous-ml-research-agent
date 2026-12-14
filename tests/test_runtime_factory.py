from pathlib import Path

from experimentforge.agent.factory import (
    OperationalRuntimeSettings,
    build_operational_runtime,
)
from experimentforge.data.openml import DatasetManifest
from experimentforge.execution.sandbox import IsolatedExperimentEngine
from experimentforge.providers.mock import MockProvider, default_planning_fixture
from experimentforge.research.planning import PlanningAdvice
from tests.test_execution_engine import loaded_task


def test_operational_runtime_factory_builds_restart_safe_mock_services(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        DatasetManifest(entries=(loaded_task().entry,)).model_dump_json(indent=2),
        encoding="utf-8",
    )
    settings = OperationalRuntimeSettings(
        _env_file=None,
        enabled=True,
        manifest_path=manifest,
        cache_root=tmp_path / "cache",
        artifact_root=tmp_path / "artifacts",
        control_root=tmp_path / "control",
        reasoning_provider="mock",
        mlflow_database=tmp_path / "metadata/mlflow.db",
        mlflow_artifacts=tmp_path / "mlflow-artifacts",
        max_splits=1,
    )
    runtime = build_operational_runtime(settings)
    assert isinstance(runtime.engine, IsolatedExperimentEngine)
    assert isinstance(runtime.reasoning_provider, MockProvider)
    assert runtime.reasoning_provider_name == "mock"
    assert runtime.max_splits == 1
    assert settings.mlflow_database.is_file()


def test_default_mock_planning_fixture_obeys_typed_contract() -> None:
    advice = PlanningAdvice.model_validate(default_planning_fixture())
    assert [item.hypothesis_id for item in advice.hypotheses] == ["H01", "H02"]
