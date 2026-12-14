from pathlib import Path

import pytest

from experimentforge.agent.graph import CampaignGraph
from experimentforge.agent.state import CampaignState, GraphBudget
from experimentforge.agent.tools import ToolAuthorizationError, authorize_tool


def state(**updates: object) -> CampaignState:
    return CampaignState(
        task_id=361235,
        objective="Improve validated regression performance reproducibly.",
        **updates,
    )


def test_campaign_state_migrates_v1_checkpoint_payload() -> None:
    payload = state().model_dump(mode="json")
    payload["schema_version"] = 1
    migrated = CampaignState.model_validate(payload)
    assert migrated.schema_version == 2
    assert migrated.candidate_specs == []
    with pytest.raises(ValueError, match="unsupported campaign state schema"):
        CampaignState.model_validate({**payload, "schema_version": 999})


def test_graph_completes_and_audits_allowlisted_workflow(tmp_path: Path) -> None:
    with CampaignGraph(tmp_path / "checkpoints.db") as graph:
        result = graph.start(state())
        assert result.status == "completed"
        assert result.experiments_used == 1
        assert result.champion_selected
        assert result.replay_verified
        assert result.report_ref is not None
        assert len(result.audit_events) == 11
        assert all(event.outcome == "completed" for event in result.audit_events)
        assert len(result.completed_nodes) == len(set(result.completed_nodes))


def test_repair_loop_is_bounded_and_can_recover(tmp_path: Path) -> None:
    with CampaignGraph(tmp_path / "checkpoints.db") as graph:
        result = graph.start(state(injected_failures_remaining=2))
        assert result.status == "completed"
        assert result.experiments_used == 3
        assert result.repairs_used == 2
        assert result.experiment_succeeded


def test_repair_and_step_budgets_fail_closed(tmp_path: Path) -> None:
    with CampaignGraph(tmp_path / "repair.db") as graph:
        repair_exhausted = graph.start(
            state(
                injected_failures_remaining=3,
                budget=GraphBudget(max_experiments=10, max_repairs=2, max_graph_steps=50),
            )
        )
        assert repair_exhausted.status == "failed"
        assert repair_exhausted.phase == "repair_exhausted"
        assert repair_exhausted.repairs_used == 2
    with CampaignGraph(tmp_path / "steps.db") as graph:
        steps_exhausted = graph.start(
            state(
                injected_failures_remaining=1,
                budget=GraphBudget(max_experiments=10, max_repairs=2, max_graph_steps=10),
            )
        )
        assert steps_exhausted.status == "failed"
        assert steps_exhausted.phase == "graph_budget_exhausted"
        assert steps_exhausted.graph_steps_used <= 10


def test_approval_pause_survives_process_restart(tmp_path: Path) -> None:
    database = tmp_path / "durable.db"
    initial = state(exceptional_action=True)
    with CampaignGraph(database) as graph:
        paused = graph.start(initial)
        assert paused.status == "paused"
        assert paused.phase == "awaiting_approval"
        campaign_id = paused.campaign_id
    with CampaignGraph(database) as recovered:
        checkpoint = recovered.snapshot(campaign_id)
        assert checkpoint.status == "paused"
        completed = recovered.resume(
            campaign_id, approve=True, approved_by="reviewer@example.test"
        )
        assert completed.status == "completed"
        assert completed.approval_granted
        assert completed.approval_granted_by == "reviewer@example.test"
        assert completed.completed_nodes.count("profile") == 1


def test_explicit_pause_resume_and_cancel(tmp_path: Path) -> None:
    with CampaignGraph(tmp_path / "pause.db") as graph:
        paused = graph.start(state(requested_action="pause"))
        assert paused.status == "paused"
        completed = graph.resume(paused.campaign_id)
        assert completed.status == "completed"
    with CampaignGraph(tmp_path / "cancel.db") as graph:
        cancelled = graph.start(state(requested_action="cancel"))
        assert cancelled.status == "cancelled"
        assert cancelled.experiments_used == 0


def test_unknown_tool_is_denied_before_dispatch() -> None:
    with pytest.raises(ToolAuthorizationError, match="not allowlisted"):
        authorize_tool("run_arbitrary_shell")


def test_terminal_transitions_and_anonymous_approval_are_denied(tmp_path: Path) -> None:
    with CampaignGraph(tmp_path / "approval.db") as graph:
        paused = graph.start(state(exceptional_action=True))
        with pytest.raises(ValueError, match="approver identity"):
            graph.resume(paused.campaign_id, approve=True)
    with CampaignGraph(tmp_path / "terminal.db") as graph:
        completed = graph.start(state())
        with pytest.raises(ValueError, match="terminal"):
            graph.pause(completed.campaign_id)
        with pytest.raises(ValueError, match="terminal"):
            graph.cancel(completed.campaign_id)
        with pytest.raises(ValueError, match="only paused"):
            graph.resume(completed.campaign_id)
