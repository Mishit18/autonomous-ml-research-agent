"""Validated construction of restart-safe operational runtime services."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from experimentforge.agent.runtime import ResearchRuntime
from experimentforge.data.openml import DatasetManifest
from experimentforge.execution.sandbox import (
    DockerWorkerPolicy,
    DockerWorkerRunner,
    IsolatedExperimentEngine,
)
from experimentforge.providers.base import ReasoningProvider
from experimentforge.providers.mock import MockProvider, default_planning_fixture
from experimentforge.providers.ollama import OllamaProvider
from experimentforge.tracking.mlflow import MLflowTracker


class OperationalRuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EXPERIMENTFORGE_OPERATIONAL_", extra="ignore"
    )

    enabled: bool = False
    manifest_path: Path = Path("data/manifests/benchmark-v1.json")
    cache_root: Path = Path("data/cache")
    artifact_root: Path = Path("artifacts")
    control_root: Path = Path("artifacts/agent-worker-control")
    worker_image: str = Field(default="experimentforge-worker:dev", min_length=1, max_length=500)
    reasoning_provider: Literal["mock", "ollama"] = "ollama"
    ollama_model: str = "qwen2.5:7b-instruct"
    mlflow_database: Path = Path("artifacts/control/mlflow.db")
    mlflow_artifacts: Path = Path("artifacts/mlflow")
    max_splits: int = Field(default=3, ge=1, le=100)


def _provider(settings: OperationalRuntimeSettings) -> ReasoningProvider:
    if settings.reasoning_provider == "mock":
        return MockProvider({"*": default_planning_fixture()})
    return OllamaProvider(model=settings.ollama_model)


def build_operational_runtime(settings: OperationalRuntimeSettings) -> ResearchRuntime:
    manifest_path = settings.manifest_path.resolve()
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    settings.mlflow_database.parent.mkdir(parents=True, exist_ok=True)
    settings.mlflow_artifacts.mkdir(parents=True, exist_ok=True)
    tracker = MLflowTracker(
        f"sqlite:///{settings.mlflow_database.resolve().as_posix()}",
        artifact_root_uri=settings.mlflow_artifacts.resolve().as_uri(),
    )
    return ResearchRuntime(
        manifest=manifest,
        cache_root=settings.cache_root,
        artifact_root=settings.artifact_root,
        engine=IsolatedExperimentEngine(
            settings.artifact_root / "workspaces",
            runner=DockerWorkerRunner(DockerWorkerPolicy(image=settings.worker_image)),
            manifest_file=manifest_path,
            cache_root=settings.cache_root,
            control_root=settings.control_root,
            tracker=tracker,
        ),
        max_splits=settings.max_splits,
        reasoning_provider=_provider(settings),
        reasoning_provider_name=settings.reasoning_provider,
    )
