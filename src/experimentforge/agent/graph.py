"""Durable, bounded LangGraph state machine for autonomous ML research."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from experimentforge.agent.state import CampaignState, audit_event
from experimentforge.agent.tools import authorize_tool
from experimentforge.persistence import migrate_control_database


class GraphState(TypedDict, total=False):
    schema_version: int
    campaign_id: str
    task_id: int
    objective: str
    status: str
    phase: str
    requested_action: str
    budget: dict[str, int]
    graph_steps_used: int
    experiments_used: int
    repairs_used: int
    completed_nodes: list[str]
    audit_events: list[dict[str, object]]
    exceptional_action: bool
    approval_required: bool
    approval_granted: bool
    approval_granted_by: str | None
    injected_failures_remaining: int
    last_failure_repairable: bool
    experiment_succeeded: bool | None
    champion_selected: bool
    replay_verified: bool
    report_ref: str | None


Route = Literal["continue", "pause", "cancel"]
AuditOutcome = Literal["allowed", "denied", "completed", "paused", "cancelled"]


def _event(
    state: GraphState, node: str, action: str, outcome: AuditOutcome, detail: str
) -> list[dict[str, object]]:
    return [
        *list(state.get("audit_events", [])),
        audit_event(
            cast(dict[str, object], state),
            node=node,
            action=action,
            outcome=outcome,
            detail=detail,
        )
    ]


def _node(tool: str, phase: str) -> Callable[[GraphState], GraphState]:
    authorize_tool(tool)

    def run(state: GraphState) -> GraphState:
        if state.get("status") == "failed":
            return {}
        completed = list(state.get("completed_nodes", []))
        if phase in completed:
            return {}
        steps = state.get("graph_steps_used", 0) + 1
        if steps > state["budget"]["max_graph_steps"]:
            return {
                "status": "failed",
                "phase": "graph_budget_exhausted",
                "audit_events": _event(
                    state, phase, tool, "denied", "graph step budget exhausted"
                ),
            }
        return {
            "status": "running",
            "phase": phase,
            "graph_steps_used": steps,
            "completed_nodes": [*completed, phase],
            "audit_events": _event(state, phase, tool, "completed", "allowlisted tool completed"),
        }

    return run


def _control(state: GraphState) -> GraphState:
    action = state.get("requested_action", "continue")
    if action == "cancel":
        return {
            "status": "cancelled",
            "phase": "cancelled",
            "audit_events": _event(
                state, "control", "cancel", "cancelled", "campaign cancelled before next node"
            ),
        }
    if action == "pause":
        return {
            "status": "paused",
            "phase": "paused",
            "audit_events": _event(
                state, "control", "pause", "paused", "campaign paused before next node"
            ),
        }
    return {"status": "running"}


def _control_route(state: GraphState) -> Route:
    action = state.get("requested_action", "continue")
    return cast(Route, action)


def _policy(state: GraphState) -> GraphState:
    phase = "policy"
    if phase in state.get("completed_nodes", []):
        return {}
    steps = state.get("graph_steps_used", 0) + 1
    if steps > state["budget"]["max_graph_steps"]:
        return {
            "status": "failed",
            "phase": "graph_budget_exhausted",
            "audit_events": _event(
                state, phase, "validate_plan", "denied", "graph step budget exhausted"
            ),
        }
    approval_required = bool(state.get("exceptional_action", False))
    approved = bool(state.get("approval_granted", False))
    if approval_required and not approved:
        return {
            "status": "paused",
            "phase": "awaiting_approval",
            "approval_required": True,
            "audit_events": _event(
                state,
                phase,
                "validate_plan",
                "paused",
                "exceptional action requires independent approval",
            ),
        }
    completed = [*list(state.get("completed_nodes", [])), phase]
    return {
        "status": "running",
        "phase": phase,
        "approval_required": approval_required,
        "completed_nodes": completed,
        "graph_steps_used": steps,
        "audit_events": _event(
            state,
            phase,
            "validate_plan",
            "completed",
            f"plan approved by {state.get('approval_granted_by') or 'policy'}",
        ),
    }


def _policy_route(state: GraphState) -> Literal["execute", "pause", "failed"]:
    if state.get("status") == "failed":
        return "failed"
    if state.get("approval_required") and not state.get("approval_granted"):
        return "pause"
    return "execute"


def _execute(state: GraphState) -> GraphState:
    steps = state.get("graph_steps_used", 0) + 1
    if steps > state["budget"]["max_graph_steps"]:
        return {
            "status": "failed",
            "phase": "graph_budget_exhausted",
            "audit_events": _event(
                state, "execute", "execute_isolated", "denied", "graph step budget exhausted"
            ),
        }
    used = state.get("experiments_used", 0)
    if used >= state["budget"]["max_experiments"]:
        return {
            "status": "failed",
            "phase": "experiment_budget_exhausted",
            "audit_events": _event(
                state, "execute", "execute_isolated", "denied", "experiment budget exhausted"
            ),
        }
    remaining = state.get("injected_failures_remaining", 0)
    succeeded = remaining == 0
    return {
        "status": "running",
        "phase": "execute",
        "graph_steps_used": steps,
        "experiments_used": used + 1,
        "injected_failures_remaining": max(remaining - 1, 0),
        "experiment_succeeded": succeeded,
        "audit_events": _event(
            state,
            "execute",
            "execute_isolated",
            "completed",
            "experiment succeeded" if succeeded else "controlled experiment failure",
        ),
    }


def _execute_route(state: GraphState) -> Literal["compare", "diagnose", "failed"]:
    if state.get("status") == "failed":
        return "failed"
    return "compare" if state.get("experiment_succeeded") else "diagnose"


def _repair(state: GraphState) -> GraphState:
    steps = state.get("graph_steps_used", 0) + 1
    if steps > state["budget"]["max_graph_steps"]:
        return {
            "status": "failed",
            "phase": "graph_budget_exhausted",
            "audit_events": _event(
                state, "repair", "repair_plan", "denied", "graph step budget exhausted"
            ),
        }
    used = state.get("repairs_used", 0)
    maximum = state["budget"]["max_repairs"]
    repairable = state.get("last_failure_repairable", True)
    if not repairable or used >= maximum:
        return {
            "status": "failed",
            "phase": "repair_exhausted",
            "audit_events": _event(
                state,
                "repair",
                "repair_plan",
                "denied",
                "failure is non-repairable or repair budget exhausted",
            ),
        }
    return {
        "status": "running",
        "phase": "repair",
        "repairs_used": used + 1,
        "graph_steps_used": steps,
        "audit_events": _event(
            state, "repair", "repair_plan", "completed", "bounded repair approved"
        ),
    }


def _repair_route(state: GraphState) -> Literal["execute", "failed"]:
    return "failed" if state.get("status") == "failed" else "execute"


def _compare(state: GraphState) -> GraphState:
    update = _node("compare_candidates", "compare")(state)
    if update.get("status") != "failed":
        update["champion_selected"] = True
    return update


def _verify(state: GraphState) -> GraphState:
    update = _node("replay_champion", "verify")(state)
    if update.get("status") != "failed" and state.get("status") != "failed":
        update["replay_verified"] = True
    return update


def _report(state: GraphState) -> GraphState:
    update = _node("write_report", "report")(state)
    if update.get("status") != "failed" and state.get("status") != "failed":
        update["report_ref"] = f"campaigns/{state['campaign_id']}/report.md"
    return update


def _complete(state: GraphState) -> GraphState:
    if state.get("status") == "failed":
        return {}
    return {
        "status": "completed",
        "phase": "completed",
        "audit_events": _event(
            state, "complete", "campaign", "completed", "all graph gates completed"
        ),
    }


def _terminal(_: GraphState) -> GraphState:
    return {}


def build_graph(checkpointer: SqliteSaver) -> CompiledStateGraph[GraphState, Any, Any, Any]:
    graph = StateGraph[GraphState, None, GraphState, GraphState](GraphState)
    graph.add_node("control", _control)
    graph.add_node("profile", RunnableLambda(_node("profile_dataset", "profile")))
    graph.add_node("leakage", RunnableLambda(_node("detect_leakage", "leakage")))
    graph.add_node("baseline", RunnableLambda(_node("run_baseline", "baseline")))
    graph.add_node(
        "hypothesize", RunnableLambda(_node("generate_hypotheses", "hypothesize"))
    )
    graph.add_node("plan", RunnableLambda(_node("validate_plan", "plan")))
    graph.add_node("policy", _policy)
    graph.add_node("execute", _execute)
    graph.add_node("diagnose", RunnableLambda(_node("diagnose_failure", "diagnose")))
    graph.add_node("repair", _repair)
    graph.add_node("compare", _compare)
    graph.add_node("verify", _verify)
    graph.add_node("report", _report)
    graph.add_node("complete", _complete)
    graph.add_node("paused", RunnableLambda(_terminal))
    graph.add_node("cancelled", RunnableLambda(_terminal))
    graph.add_node("failed", RunnableLambda(_terminal))
    graph.add_edge(START, "control")
    graph.add_conditional_edges(
        "control", _control_route, {"continue": "profile", "pause": "paused", "cancel": "cancelled"}
    )
    graph.add_edge("profile", "leakage")
    graph.add_edge("leakage", "baseline")
    graph.add_edge("baseline", "hypothesize")
    graph.add_edge("hypothesize", "plan")
    graph.add_edge("plan", "policy")
    graph.add_conditional_edges(
        "policy", _policy_route, {"execute": "execute", "pause": "paused", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "execute",
        _execute_route,
        {"compare": "compare", "diagnose": "diagnose", "failed": "failed"},
    )
    graph.add_edge("diagnose", "repair")
    graph.add_conditional_edges(
        "repair", _repair_route, {"execute": "execute", "failed": "failed"}
    )
    graph.add_edge("compare", "verify")
    graph.add_edge("verify", "report")
    graph.add_edge("report", "complete")
    for terminal in ("complete", "paused", "cancelled", "failed"):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer, name="experimentforge-research-agent")


class CampaignGraph:
    """Owns a durable SQLite checkpointer and validated control methods."""

    def __init__(self, database: Path) -> None:
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database, check_same_thread=False)
        migrate_control_database(self._connection)
        self._checkpointer = SqliteSaver(self._connection)
        self._checkpointer.setup()
        self.graph = build_graph(self._checkpointer)

    @staticmethod
    def _config(campaign_id: UUID | str) -> RunnableConfig:
        return {"configurable": {"thread_id": str(campaign_id)}}

    def start(self, state: CampaignState) -> CampaignState:
        output = self.graph.invoke(
            cast(GraphState, state.graph_payload()), self._config(state.campaign_id)
        )
        return CampaignState.model_validate(output)

    def snapshot(self, campaign_id: UUID | str) -> CampaignState:
        snapshot = self.graph.get_state(self._config(campaign_id))
        if not snapshot.values:
            raise KeyError(f"campaign checkpoint does not exist: {campaign_id}")
        return CampaignState.model_validate(snapshot.values)

    def resume(
        self,
        campaign_id: UUID | str,
        *,
        approve: bool = False,
        approved_by: str | None = None,
    ) -> CampaignState:
        current = self.snapshot(campaign_id)
        if current.status != "paused":
            raise ValueError(f"only paused campaigns can resume, not {current.status}")
        if approve and not approved_by:
            raise ValueError("exceptional approval requires an approver identity")
        update = current.model_copy(
            update={
                "requested_action": "continue",
                "status": "running",
                "approval_granted": current.approval_granted or approve,
                "approval_granted_by": current.approval_granted_by or approved_by,
            }
        )
        return self.start(update)

    def pause(self, campaign_id: UUID | str) -> CampaignState:
        snapshot = self.snapshot(campaign_id)
        if snapshot.status in {"completed", "cancelled", "failed"}:
            raise ValueError(f"terminal campaign cannot pause: {snapshot.status}")
        current = snapshot.model_copy(update={"requested_action": "pause"})
        return self.start(current)

    def cancel(self, campaign_id: UUID | str) -> CampaignState:
        snapshot = self.snapshot(campaign_id)
        if snapshot.status in {"completed", "cancelled", "failed"}:
            raise ValueError(f"terminal campaign cannot cancel: {snapshot.status}")
        current = snapshot.model_copy(update={"requested_action": "cancel"})
        return self.start(current)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> CampaignGraph:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
