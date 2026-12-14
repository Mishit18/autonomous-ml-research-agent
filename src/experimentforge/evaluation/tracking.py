"""Cross-verify published experiment artifacts against an MLflow-compatible store."""

from __future__ import annotations

from pathlib import Path

from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict

from experimentforge.execution.engine import ExperimentEngine


class TrackedRunEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    workspace: str
    experiment_id: str
    tracking_run_id: str
    status: str
    model_family: str
    metric: str
    mean_score: float
    std_score: float
    hosted_cost_usd: float
    experiment_id_matches: bool
    metrics_match: bool
    model_family_matches: bool


class TrackingEvidenceReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    experiment_name: str
    workspace_runs: int
    tracking_runs: int
    unique_tracking_ids: int
    finished_runs: int
    matched_experiment_ids: int
    matched_metrics: int
    matched_model_families: int
    zero_cost_runs: int
    runs: tuple[TrackedRunEvidence, ...]
    passed: bool


def evaluate_operational_tracking(
    workspace_root: Path,
    tracking_uri: str,
    *,
    experiment_name: str = "ExperimentForge",
) -> TrackingEvidenceReport:
    root = workspace_root.resolve()
    engine = ExperimentEngine(root)
    records = []
    for run_path in sorted(root.rglob("run.json")):
        relative = run_path.parent.relative_to(root).as_posix()
        records.append((relative, engine.verify_workspace(relative)))

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    tracking_runs = (
        [] if experiment is None else client.search_runs([experiment.experiment_id])
    )
    tracking_ids = [record.tracking_run_id for _relative, record in records]
    finished = matched_ids = matched_metrics = matched_families = zero_cost = 0
    evidence = []
    for relative, record in records:
        if record.tracking_run_id is None:
            continue
        run = client.get_run(record.tracking_run_id)
        id_matches = (
            run.data.tags.get("experimentforge.experiment_id") == record.experiment_id
        )
        metrics_match = (
            run.data.metrics.get("mean_score") == record.mean_score
            and run.data.metrics.get("std_score") == record.std_score
        )
        family_matches = run.data.params.get("model_family") == record.model_family
        finished += run.info.status == "FINISHED"
        matched_ids += id_matches
        matched_metrics += metrics_match
        matched_families += family_matches
        zero_cost += run.data.metrics.get("hosted_cost_usd") == 0.0
        evidence.append(
            TrackedRunEvidence(
                workspace=relative,
                experiment_id=record.experiment_id,
                tracking_run_id=record.tracking_run_id,
                status=run.info.status,
                model_family=record.model_family,
                metric=record.metric,
                mean_score=record.mean_score,
                std_score=record.std_score,
                hosted_cost_usd=float(run.data.metrics.get("hosted_cost_usd", -1)),
                experiment_id_matches=id_matches,
                metrics_match=metrics_match,
                model_family_matches=family_matches,
            )
        )

    count = len(records)
    unique = len({item for item in tracking_ids if item is not None})
    passed = (
        count > 0
        and len(tracking_runs) == count
        and unique == count
        and finished == count
        and matched_ids == count
        and matched_metrics == count
        and matched_families == count
        and zero_cost == count
    )
    return TrackingEvidenceReport(
        experiment_name=experiment_name,
        workspace_runs=count,
        tracking_runs=len(tracking_runs),
        unique_tracking_ids=unique,
        finished_runs=finished,
        matched_experiment_ids=matched_ids,
        matched_metrics=matched_metrics,
        matched_model_families=matched_families,
        zero_cost_runs=zero_cost,
        runs=tuple(evidence),
        passed=passed,
    )
