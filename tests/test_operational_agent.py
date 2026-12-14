from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experimentforge.agent.graph import CampaignGraph
from experimentforge.agent.runtime import ResearchRuntime
from experimentforge.agent.state import CampaignState
from experimentforge.data.loader import LoadedTask
from experimentforge.data.openml import DatasetManifest
from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import ExperimentEngine, RunRecord
from experimentforge.providers.mock import MockProvider
from tests.test_execution_engine import loaded_task


def test_operational_graph_runs_real_artifact_backed_workflow_and_recovers(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    monkeypatch.setattr("experimentforge.agent.runtime.load_task", lambda *_: task)  # type: ignore[attr-defined]
    artifacts = tmp_path / "artifacts"
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(ValueError, match="artifact_root/workspaces"):
        ResearchRuntime(
            manifest=DatasetManifest(entries=(task.entry,)),
            cache_root=cache,
            artifact_root=artifacts,
            engine=ExperimentEngine(tmp_path / "wrong-workspace-root"),
            max_splits=1,
        )
    with pytest.raises(ValueError, match="named reasoning provider"):
        ResearchRuntime(
            manifest=DatasetManifest(entries=(task.entry,)),
            cache_root=cache,
            artifact_root=artifacts,
            engine=ExperimentEngine(artifacts / "workspaces"),
            max_splits=1,
            reasoning_provider_name="mock",
        )
    with pytest.raises(ValueError, match="non-deterministic provider name"):
        ResearchRuntime(
            manifest=DatasetManifest(entries=(task.entry,)),
            cache_root=cache,
            artifact_root=artifacts,
            engine=ExperimentEngine(artifacts / "workspaces"),
            max_splits=1,
            reasoning_provider=MockProvider({}),
        )
    runtime = ResearchRuntime(
        manifest=DatasetManifest(entries=(task.entry,)),
        cache_root=cache,
        artifact_root=artifacts,
        engine=ExperimentEngine(artifacts / "workspaces"),
        max_splits=1,
        reasoning_provider=MockProvider(
            {
                "*": {
                    "hypotheses": [
                        {
                            "hypothesis_id": "H01",
                            "category": "model_class",
                            "statement": (
                                "Mock advice tests a bounded nonlinear boosting challenger."
                            ),
                            "rationale": (
                                "The profile and measured linear baseline support this controlled "
                                "comparison."
                            ),
                            "expected_direction": "improve",
                            "evidence_refs": ["profile:feature-types", "baseline:linear"],
                            "priority": 5,
                        },
                        {
                            "hypothesis_id": "H02",
                            "category": "model_class",
                            "statement": (
                                "Mock advice tests a distinct randomized ensemble challenger."
                            ),
                            "rationale": (
                                "The profile and dummy baseline support this second bounded "
                                "comparison."
                            ),
                            "expected_direction": "inconclusive",
                            "evidence_refs": ["profile:rows-features", "baseline:dummy"],
                            "priority": 4,
                        },
                    ]
                }
            }
        ),
        reasoning_provider_name="mock",
    )
    database = tmp_path / "campaigns.db"
    initial = CampaignState(
        task_id=task.entry.task_id,
        objective="Improve validated classification performance with reproducible evidence.",
        execution_mode="operational",
    )
    with CampaignGraph(database, runtime=runtime) as graph:
        completed = graph.start(initial)
    assert completed.status == "completed"
    assert completed.experiments_used == 4
    assert len(completed.experiment_refs) == 2
    assert completed.champion_selected
    assert completed.replay_verified
    assert completed.report_ref is not None
    for reference in (
        completed.profile_ref,
        *completed.baseline_refs,
        completed.hypotheses_ref,
        completed.plan_ref,
        *completed.experiment_refs,
        completed.comparison_ref,
        completed.replay_ref,
        completed.report_ref,
    ):
        assert reference is not None
        assert (artifacts / reference).is_file()
    with CampaignGraph(database, runtime=runtime) as recovered:
        snapshot = recovered.snapshot(completed.campaign_id)
    assert snapshot == completed
    assert len(snapshot.audit_events) == 12
    hypothesis_bundle = json.loads(
        (artifacts / str(completed.hypotheses_ref)).read_text(encoding="utf-8")
    )
    assert hypothesis_bundle["reasoning_provider"] == "mock"
    assert hypothesis_bundle["executable_plan_source"] == "deterministic_policy_compiler"
    assert (artifacts / f"campaigns/{completed.campaign_id}/planning-advice.json").is_file()
    payload = completed.model_dump(mode="json")
    assert (artifacts / runtime.profile(payload)["profile_ref"]).is_file()
    assert runtime.leakage(payload)["profile_ref"] == completed.profile_ref
    assert runtime.baselines(payload)["baseline_refs"] == completed.baseline_refs
    assert len(runtime.hypothesize(payload)["candidate_specs"]) == 2
    assert runtime.plan(payload)["plan_ref"] == completed.plan_ref
    assert runtime.execute_one(payload)["experiment_succeeded"] is True
    assert runtime.verify(payload)["replay_verified"] is True
    assert runtime.report(payload)["report_ref"] == completed.report_ref
    with pytest.raises(ValueError, match="exactly one manifest entry"):
        runtime._entry(999)
    with pytest.raises(ValueError, match="missing or unsafe"):
        runtime._read_result("../../outside.json")
    with pytest.raises(RuntimeError, match="baseline execution would exceed"):
        runtime.baselines(
            {
                **payload,
                "budget": {"max_experiments": 1, "max_repairs": 2, "max_graph_steps": 50},
                "experiments_used": 0,
            }
        )


def test_operational_graph_diagnoses_repairs_and_retries_timeout(
    tmp_path: Path, monkeypatch: object
) -> None:
    task = loaded_task()
    monkeypatch.setattr("experimentforge.agent.runtime.load_task", lambda *_: task)  # type: ignore[attr-defined]

    class FlakyEngine(ExperimentEngine):
        failed = False
        failed_experiment_id = None

        def execute(
            self,
            spec: ExperimentSpec,
            loaded: LoadedTask,
            *,
            max_splits: int | None = None,
            parent_run_id: str | None = None,
        ) -> RunRecord:
            if (
                "candidate-01" in spec.workspace
                and "repair-" not in spec.workspace
                and not self.failed
            ):
                self.failed = True
                self.failed_experiment_id = spec.experiment_id
                raise TimeoutError("controlled candidate timed out")
            return super().execute(
                spec,
                loaded,
                max_splits=max_splits,
                parent_run_id=parent_run_id,
            )

    artifacts = tmp_path / "artifacts"
    cache = tmp_path / "cache"
    cache.mkdir()
    runtime = ResearchRuntime(
        manifest=DatasetManifest(entries=(task.entry,)),
        cache_root=cache,
        artifact_root=artifacts,
        engine=FlakyEngine(artifacts / "workspaces"),
        max_splits=1,
    )
    initial = CampaignState(
        task_id=task.entry.task_id,
        objective="Recover one controlled timeout through bounded diagnosis and repair.",
        execution_mode="operational",
    )
    with CampaignGraph(tmp_path / "repair.db", runtime=runtime) as graph:
        completed = graph.start(initial)
    assert completed.status == "completed"
    assert completed.repairs_used == 1
    assert completed.experiments_used == 5
    assert completed.diagnosis_ref is None
    assert len(completed.failure_history) == 1
    assert len(completed.diagnosis_history) == 1
    assert len(completed.repair_history) == 1
    assert all(
        (artifacts / reference).is_file()
        for reference in (
            *completed.failure_history,
            *completed.diagnosis_history,
            *completed.repair_history,
        )
    )
    assert any(event.node == "diagnose" for event in completed.audit_events)
    assert any(event.node == "repair" for event in completed.audit_events)
    assert completed.candidate_specs[0].model_parameters["max_iter"] == 100
    assert "repair-1" in completed.candidate_specs[0].workspace
    assert completed.candidate_specs[0].experiment_id != runtime.engine.failed_experiment_id


def test_operational_graph_blocks_critical_target_copy_and_mode_mismatch(
    tmp_path: Path, monkeypatch: object
) -> None:
    clean = loaded_task()
    features = clean.features.copy()
    features["target_copy"] = pd.Series(clean.target).to_numpy()
    features.iloc[16] = features.iloc[0]
    task = LoadedTask(clean.entry, features, clean.target, clean.splits)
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
    with CampaignGraph(tmp_path / "blocked.db", runtime=runtime) as graph:
        blocked = graph.start(
            CampaignState(
                task_id=task.entry.task_id,
                objective="Reject experimentation when critical target leakage is detected.",
                execution_mode="operational",
            )
        )
        assert blocked.status == "failed"
        assert blocked.phase == "plan_failed"
        with pytest.raises(ValueError, match="requires the operational graph"):
            graph.start(
                CampaignState(
                    task_id=task.entry.task_id,
                    objective="This semantic checkpoint must not enter an operational graph.",
                )
            )
