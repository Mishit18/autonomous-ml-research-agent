"""Hash-verified latency, utilization, resource, and cost reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import WorkerOutcome
from experimentforge.research.comparison import result_from_mapping


class OperationalMetricsReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_id: int
    model_family: str
    metric: str
    mean_score: float
    fold_count: int
    worker_elapsed_seconds: float
    total_fit_seconds: float
    total_predict_seconds: float
    utilization_samples: int
    max_cpu_percent: float
    allocated_cpu_cores: int
    peak_memory_bytes: int
    allocated_memory_bytes: int
    peak_memory_fraction: float
    timeout_seconds: int
    timed_out: bool
    hosted_cost_usd: float = Field(ge=0, le=5)
    hosted_lifetime_cap_usd: float = Field(ge=0, le=5)
    artifact_hashes_verified: Literal[True]
    resource_ceilings_respected: bool
    passed: bool


def build_operational_metrics_report(
    workspace_root: Path,
    workspace: str,
    outcome_path: Path,
    *,
    hosted_cost_usd: float = 0.0,
    hosted_lifetime_cap_usd: float = 5.0,
) -> OperationalMetricsReport:
    """Verify a completed run and summarize measured worker operations."""

    engine = ExperimentEngine(workspace_root)
    run = engine.verify_workspace(workspace)
    directory = (workspace_root.resolve() / workspace).resolve()
    spec = ExperimentSpec.model_validate_json(
        (directory / "spec.json").read_text(encoding="utf-8")
    )
    result = result_from_mapping(
        json.loads((directory / "result.json").read_text(encoding="utf-8"))
    )
    outcome = WorkerOutcome.model_validate_json(outcome_path.read_text(encoding="utf-8"))
    allocated_memory = spec.resources.memory_gb * 1024**3
    ceilings_respected = (
        not outcome.timed_out
        and outcome.exit_code == 0
        and outcome.elapsed_seconds <= spec.resources.timeout_seconds
        and outcome.peak_memory_bytes <= allocated_memory
        and outcome.max_cpu_percent <= spec.resources.cpu_cores * 100 * 1.05
        and hosted_cost_usd <= hosted_lifetime_cap_usd
    )
    return OperationalMetricsReport(
        task_id=run.task_id,
        model_family=run.model_family,
        metric=run.metric,
        mean_score=run.mean_score,
        fold_count=run.fold_count,
        worker_elapsed_seconds=outcome.elapsed_seconds,
        total_fit_seconds=sum(item.fit_seconds for item in result.fold_results),
        total_predict_seconds=sum(item.predict_seconds for item in result.fold_results),
        utilization_samples=outcome.utilization_samples,
        max_cpu_percent=outcome.max_cpu_percent,
        allocated_cpu_cores=spec.resources.cpu_cores,
        peak_memory_bytes=outcome.peak_memory_bytes,
        allocated_memory_bytes=allocated_memory,
        peak_memory_fraction=outcome.peak_memory_bytes / allocated_memory,
        timeout_seconds=spec.resources.timeout_seconds,
        timed_out=outcome.timed_out,
        hosted_cost_usd=hosted_cost_usd,
        hosted_lifetime_cap_usd=hosted_lifetime_cap_usd,
        artifact_hashes_verified=True,
        resource_ceilings_respected=ceilings_respected,
        passed=ceilings_respected and outcome.utilization_samples > 0,
    )
