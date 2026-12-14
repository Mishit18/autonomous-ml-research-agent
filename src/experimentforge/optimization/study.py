"""Optuna adapter constrained by ExperimentForge's typed compiler."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal
from uuid import uuid4

import optuna
from pydantic import BaseModel, ConfigDict, Field

from experimentforge.data.loader import LoadedTask
from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import IsolatedExperimentEngine


class StudyBudget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_trials: int = Field(default=20, ge=1, le=100)
    timeout_seconds: int = Field(default=3_600, ge=10, le=86_400)
    max_splits: int = Field(default=3, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class TrialSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    state: str
    score: float | None
    parameters: dict[str, Any]
    experiment_id: str | None = None
    workspace: str | None = None


class StudySummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    study_name: str
    direction: str
    requested_trials: int
    completed_trials: int
    best_trial: int
    best_score: float
    best_parameters: dict[str, Any]
    trials: tuple[TrialSummary, ...]


def _suggest(trial: optuna.Trial, family: str) -> dict[str, int | float]:
    if family == "linear":
        return {
            "regularization": trial.suggest_float("regularization", 1e-3, 100, log=True),
            "max_iter": 2_000,
        }
    if family in {"random_forest", "extra_trees"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [3, 5, 10, 20]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if family == "hist_gradient_boosting":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 50, 300, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10, log=True),
        }
    raise ValueError(f"model family does not have an optimization space: {family}")


class OptunaStudyRunner:
    def __init__(self, engine: ExperimentEngine | IsolatedExperimentEngine) -> None:
        self.engine = engine

    def run(self, base_spec: ExperimentSpec, task: LoadedTask, budget: StudyBudget) -> StudySummary:
        if base_spec.model_family in {"dummy", "mlp"}:
            raise ValueError(f"bounded study is unavailable for {base_spec.model_family}")
        study_root = self.engine.workspace_root / base_spec.workspace
        study_root.mkdir(parents=True, exist_ok=True)
        storage_path = (study_root / "optuna.db").resolve()
        storage_url = f"sqlite:///{storage_path.as_posix()}"
        direction: Literal["maximize", "minimize"] = (
            "maximize" if base_spec.primary_metric in {"roc_auc", "accuracy", "r2"} else "minimize"
        )
        summary_path = study_root / "study.json"
        if summary_path.is_file():
            previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            study_name = str(previous_summary["study_name"])
        else:
            identity = {
                "task_id": task.entry.task_id,
                "model_family": base_spec.model_family,
                "workspace": base_spec.workspace,
                "metric": base_spec.primary_metric,
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:12]
            study_name = f"task-{task.entry.task_id}-{base_spec.model_family}-{digest}"
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            load_if_exists=True,
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=budget.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3),
        )
        locked_budget = {
            "max_trials": budget.max_trials,
            "max_splits": budget.max_splits,
            "seed": budget.seed,
        }
        recorded_budget = study.user_attrs.get("locked_budget")
        if recorded_budget is None:
            study.set_user_attr("locked_budget", locked_budget)
        elif recorded_budget != locked_budget:
            raise ValueError(f"resume budget differs from locked study budget: {recorded_budget}")
        remaining = max(0, budget.max_trials - len(study.trials))
        parent_run_id = study.user_attrs.get("tracking_parent_run_id")
        if remaining and self.engine.tracker is not None and parent_run_id is None:
            parent_run_id = self.engine.tracker.start_parent(
                study_name,
                {
                    "experimentforge.task_id": str(task.entry.task_id),
                    "experimentforge.model_family": base_spec.model_family,
                    "experimentforge.max_trials": str(budget.max_trials),
                },
            )
            study.set_user_attr("tracking_parent_run_id", parent_run_id)

        def objective(trial: optuna.Trial) -> float:
            parameters = _suggest(trial, base_spec.model_family)
            payload = base_spec.model_dump(mode="json")
            payload.update(
                {
                    "experiment_id": str(uuid4()),
                    "model_parameters": parameters,
                    "workspace": f"{base_spec.workspace}/trial-{trial.number:04d}",
                }
            )
            trial_spec = ExperimentSpec.model_validate(payload)
            record = self.engine.execute(
                trial_spec,
                task,
                max_splits=budget.max_splits,
                parent_run_id=parent_run_id,
            )
            trial.set_user_attr("experiment_id", record.experiment_id)
            trial.set_user_attr("workspace", trial_spec.workspace)
            trial.report(record.mean_score, step=0)
            if trial.should_prune():
                raise optuna.TrialPruned()
            return record.mean_score

        if remaining:
            try:
                study.optimize(
                    objective,
                    n_trials=remaining,
                    timeout=budget.timeout_seconds,
                    n_jobs=1,
                    gc_after_trial=True,
                    show_progress_bar=False,
                )
            except Exception:
                if self.engine.tracker is not None and parent_run_id is not None:
                    self.engine.tracker.finish_parent(parent_run_id, "FAILED")
                raise
        completed = [
            trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        if not completed:
            raise RuntimeError("study finished without a completed trial")
        summary = StudySummary(
            study_name=study.study_name,
            direction=direction,
            requested_trials=budget.max_trials,
            completed_trials=len(completed),
            best_trial=study.best_trial.number,
            best_score=study.best_value,
            best_parameters=study.best_params,
            trials=tuple(
                TrialSummary(
                    number=trial.number,
                    state=trial.state.name.lower(),
                    score=trial.value,
                    parameters=trial.params,
                    experiment_id=trial.user_attrs.get("experiment_id"),
                    workspace=trial.user_attrs.get("workspace"),
                )
                for trial in study.trials
            ),
        )
        summary_path.write_text(
            json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if remaining and self.engine.tracker is not None and parent_run_id is not None:
            self.engine.tracker.finish_parent(
                parent_run_id,
                "FINISHED",
                {
                    "best_score": summary.best_score,
                    "completed_trials": float(summary.completed_trials),
                },
            )
        return summary
