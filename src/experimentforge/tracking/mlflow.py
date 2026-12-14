"""MLflow-backed provenance, metric, parameter, and artifact tracking."""

from __future__ import annotations

import json
import time
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import RunRecord


class MLflowTracker:
    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str = "ExperimentForge",
        artifact_root_uri: str | None = None,
    ) -> None:
        self.client = MlflowClient(tracking_uri=tracking_uri)
        experiment = self.client.get_experiment_by_name(experiment_name)
        self.experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self.client.create_experiment(experiment_name, artifact_location=artifact_root_uri)
        )

    def _create_run(self, spec: ExperimentSpec, status: str, parent_run_id: str | None = None):  # type: ignore[no-untyped-def]
        existing = self.client.search_runs(
            [self.experiment_id],
            filter_string=(
                "tags.`experimentforge.experiment_id` = "
                f"'{spec.experiment_id}'"
            ),
            max_results=2,
        )
        if len(existing) > 1:
            raise RuntimeError("multiple tracking runs share one experiment ID")
        if existing:
            return existing[0]
        tags = {
            "experimentforge.status": status,
            "experimentforge.experiment_id": str(spec.experiment_id),
            "experimentforge.task_id": str(spec.dataset.task_id),
            "experimentforge.dataset_sha256": spec.dataset.sha256,
            "experimentforge.model_family": spec.model_family,
        }
        if parent_run_id is not None:
            tags["mlflow.parentRunId"] = parent_run_id
        return self.client.create_run(
            self.experiment_id,
            run_name=f"task-{spec.dataset.task_id}-{spec.model_family}",
            tags=tags,
        )

    @staticmethod
    def _parameters(spec: ExperimentSpec) -> list[Param]:
        parameters = [
            Param("model_family", spec.model_family),
            Param("seed", str(spec.seed)),
            Param("primary_metric", spec.primary_metric),
            Param("dataset_id", str(spec.dataset.dataset_id)),
            Param("dataset_version", str(spec.dataset.dataset_version)),
            Param("cpu_cores", str(spec.resources.cpu_cores)),
            Param("memory_gb", str(spec.resources.memory_gb)),
            Param("timeout_seconds", str(spec.resources.timeout_seconds)),
        ]
        parameters.extend(
            Param(f"model.{key}", json.dumps(value, sort_keys=True))
            for key, value in sorted(spec.model_parameters.items())
        )
        return parameters

    def log_completed(
        self,
        spec: ExperimentSpec,
        record: RunRecord,
        workspace: Path,
        parent_run_id: str | None = None,
    ) -> str:
        run = self._create_run(spec, "completed", parent_run_id)
        run_id = str(run.info.run_id)
        timestamp = int(time.time() * 1_000)
        result = json.loads((workspace / "result.json").read_text(encoding="utf-8"))
        metrics = [
            Metric("mean_score", record.mean_score, timestamp, 0),
            Metric("std_score", record.std_score, timestamp, 0),
            Metric("hosted_cost_usd", 0.0, timestamp, 0),
        ]
        metrics.extend(
            Metric("fold_score", float(fold["score"]), timestamp, index)
            for index, fold in enumerate(result["fold_results"])
        )
        self.client.log_batch(
            run_id,
            metrics=metrics,
            params=self._parameters(spec),
            tags=[
                RunTag("experimentforge.metric", record.metric),
                RunTag("experimentforge.workspace", spec.workspace),
            ],
        )
        self.client.log_artifacts(run_id, str(workspace))
        self.client.set_terminated(run_id, status="FINISHED")
        return run_id

    def log_failed(
        self,
        spec: ExperimentSpec,
        error: Exception,
        workspace: Path,
        parent_run_id: str | None = None,
    ) -> str:
        run = self._create_run(spec, "failed", parent_run_id)
        run_id = str(run.info.run_id)
        self.client.log_batch(
            run_id,
            metrics=[Metric("hosted_cost_usd", 0.0, int(time.time() * 1_000), 0)],
            params=self._parameters(spec),
            tags=[
                RunTag("experimentforge.error_type", type(error).__name__),
                RunTag("experimentforge.error_message", str(error)[:5_000]),
            ],
        )
        self.client.log_artifacts(run_id, str(workspace))
        self.client.set_terminated(run_id, status="FAILED")
        return run_id

    def start_parent(self, name: str, tags: dict[str, str]) -> str:
        run = self.client.create_run(
            self.experiment_id,
            run_name=name,
            tags={**tags, "experimentforge.run_kind": "study"},
        )
        return str(run.info.run_id)

    def finish_parent(
        self, run_id: str, status: str, metrics: dict[str, float] | None = None
    ) -> None:
        if metrics:
            timestamp = int(time.time() * 1_000)
            self.client.log_batch(
                run_id,
                metrics=[
                    Metric(key, value, timestamp, 0) for key, value in sorted(metrics.items())
                ],
            )
        self.client.set_terminated(run_id, status=status)
