"""Durable, bounded LangGraph state machine for autonomous ML research."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from experimentforge.agent.state import CampaignState, audit_event
from experimentforge.agent.tools import authorize_tool
from experimentforge.persistence import migrate_control_database

if TYPE_CHECKING:
    from experimentforge.agent.runtime import ResearchRuntime


class GraphState(TypedDict, total=False):
    schema_version: int
    campaign_id: str
    task_id: int
    objective: str
    execution_mode: str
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
    profile_ref: str | None
    baseline_refs: list[str]
    hypotheses_ref: str | None
    plan_ref: str | None
    candidate_specs: list[dict[str, object]]
    next_experiment_index: int
    experiment_refs: list[str]
    failure_ref: str | None
    diagnosis_ref: str | None
    failure_history: list[str]
    diagnosis_history: list[str]
    repair_history: list[str]
    comparison_ref: str | None
    champion_workspace: str | None
    replay_ref: str | None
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


def _operational_once(
    runtime: ResearchRuntime,
    *,
    phase: str,
    tool: str,
    operation: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[GraphState], GraphState]:
    authorize_tool(tool)

    def run(state: GraphState) -> GraphState:
        if phase in state.get("completed_nodes", []):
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
        try:
            update = operation(cast(dict[str, Any], state))
        except Exception as error:
            return {
                "status": "failed",
                "phase": f"{phase}_failed",
                "graph_steps_used": steps,
                "audit_events": _event(
                    state, phase, tool, "denied", f"{type(error).__name__}: {error}"
                ),
            }
        return cast(
            GraphState,
            {
                **update,
                "status": "running",
                "phase": phase,
                "graph_steps_used": steps,
                "completed_nodes": [*state.get("completed_nodes", []), phase],
                "audit_events": _event(
                    state, phase, tool, "completed", "artifact-backed operation completed"
                ),
            },
        )

    return run


def _operational_execute(runtime: ResearchRuntime) -> Callable[[GraphState], GraphState]:
    authorize_tool("execute_isolated")

    def run(state: GraphState) -> GraphState:
        steps = state.get("graph_steps_used", 0) + 1
        if steps > state["budget"]["max_graph_steps"]:
            return {
                "status": "failed",
                "phase": "graph_budget_exhausted",
                "audit_events": _event(
                    state, "execute", "execute_isolated", "denied", "graph budget exhausted"
                ),
            }
        try:
            update = runtime.execute_one(cast(dict[str, Any], state))
        except Exception as error:
            return {
                "status": "failed",
                "phase": "execute_failed",
                "graph_steps_used": steps,
                "audit_events": _event(
                    state,
                    "execute",
                    "execute_isolated",
                    "denied",
                    f"{type(error).__name__}: {error}",
                ),
            }
        complete = int(update.get("next_experiment_index", 0)) >= len(
            state.get("candidate_specs", [])
        )
        completed = list(state.get("completed_nodes", []))
        if complete and bool(update.get("experiment_succeeded")) and "execute" not in completed:
            completed.append("execute")
        detail = (
            "candidate experiment completed"
            if update.get("experiment_succeeded")
            else "candidate experiment failed with preserved evidence"
        )
        return cast(
            GraphState,
            {
                **update,
                "status": "running",
                "phase": "execute",
                "graph_steps_used": steps,
                "completed_nodes": completed,
                "audit_events": _event(
                    state, "execute", "execute_isolated", "completed", detail
                ),
            },
        )

    return run


def _operational_execute_route(
    state: GraphState,
) -> Literal["execute", "compare", "diagnose", "failed"]:
    if state.get("status") == "failed":
        return "failed"
    if not state.get("experiment_succeeded"):
        return "diagnose"
    if state.get("next_experiment_index", 0) < len(state.get("candidate_specs", [])):
        return "execute"
    return "compare"


def _operational_continue_route(state: GraphState) -> Literal["continue", "failed"]:
    return "failed" if state.get("status") == "failed" else "continue"


def _operational_repeatable(
    *,
    phase: str,
    tool: str,
    operation: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[GraphState], GraphState]:
    authorize_tool(tool)

    def run(state: GraphState) -> GraphState:
        steps = state.get("graph_steps_used", 0) + 1
        if steps > state["budget"]["max_graph_steps"]:
            return {
                "status": "failed",
                "phase": "graph_budget_exhausted",
                "audit_events": _event(
                    state, phase, tool, "denied", "graph step budget exhausted"
                ),
            }
        try:
            update = operation(cast(dict[str, Any], state))
        except Exception as error:
            return {
                "status": "failed",
                "phase": f"{phase}_failed",
                "graph_steps_used": steps,
                "audit_events": _event(
                    state, phase, tool, "denied", f"{type(error).__name__}: {error}"
                ),
            }
        return cast(
            GraphState,
            {
                **update,
                "status": "running",
                "phase": phase,
                "graph_steps_used": steps,
                "audit_events": _event(
                    state, phase, tool, "completed", "bounded recovery operation completed"
                ),
            },
        )

    return run


def build_operational_graph(
    checkpointer: SqliteSaver, runtime: ResearchRuntime
) -> CompiledStateGraph[GraphState, Any, Any, Any]:
    graph = StateGraph[GraphState, None, GraphState, GraphState](GraphState)
    graph.add_node("control", _control)
    graph.add_node(
        "profile",
        RunnableLambda(
            _operational_once(
                runtime, phase="profile", tool="profile_dataset", operation=runtime.profile
            )
        ),
    )
    graph.add_node(
        "leakage",
        RunnableLambda(
            _operational_once(
                runtime, phase="leakage", tool="detect_leakage", operation=runtime.leakage
            )
        ),
    )
    graph.add_node(
        "baseline",
        RunnableLambda(
            _operational_once(
                runtime, phase="baseline", tool="run_baseline", operation=runtime.baselines
            )
        ),
    )
    graph.add_node(
        "hypothesize",
        RunnableLambda(
            _operational_once(
                runtime,
                phase="hypothesize",
                tool="generate_hypotheses",
                operation=runtime.hypothesize,
            )
        ),
    )
    graph.add_node(
        "plan",
        RunnableLambda(
            _operational_once(
                runtime, phase="plan", tool="validate_plan", operation=runtime.plan
            )
        ),
    )
    graph.add_node("policy", _policy)
    graph.add_node("execute", RunnableLambda(_operational_execute(runtime)))
    graph.add_node(
        "diagnose",
        RunnableLambda(
            _operational_repeatable(
                phase="diagnose", tool="diagnose_failure", operation=runtime.diagnose
            )
        ),
    )
    graph.add_node(
        "repair",
        RunnableLambda(
            _operational_repeatable(
                phase="repair", tool="repair_plan", operation=runtime.repair
            )
        ),
    )
    graph.add_node(
        "compare",
        RunnableLambda(
            _operational_once(
                runtime, phase="compare", tool="compare_candidates", operation=runtime.compare
            )
        ),
    )
    graph.add_node(
        "verify",
        RunnableLambda(
            _operational_once(
                runtime, phase="verify", tool="replay_champion", operation=runtime.verify
            )
        ),
    )
    graph.add_node(
        "report",
        RunnableLambda(
            _operational_once(
                runtime, phase="report", tool="write_report", operation=runtime.report
            )
        ),
    )
    graph.add_node("complete", _complete)
    graph.add_node("paused", RunnableLambda(_terminal))
    graph.add_node("cancelled", RunnableLambda(_terminal))
    graph.add_node("failed", RunnableLambda(_terminal))
    graph.add_edge(START, "control")
    graph.add_conditional_edges(
        "control", _control_route, {"continue": "profile", "pause": "paused", "cancel": "cancelled"}
    )
    graph.add_conditional_edges(
        "profile", _operational_continue_route, {"continue": "leakage", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "leakage", _operational_continue_route, {"continue": "baseline", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "baseline", _operational_continue_route, {"continue": "hypothesize", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "hypothesize", _operational_continue_route, {"continue": "plan", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "plan", _operational_continue_route, {"continue": "policy", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "policy", _policy_route, {"execute": "execute", "pause": "paused", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "execute",
        _operational_execute_route,
        {
            "execute": "execute",
            "compare": "compare",
            "diagnose": "diagnose",
            "failed": "failed",
        },
    )
    graph.add_edge("diagnose", "repair")
    graph.add_conditional_edges(
        "repair", _repair_route, {"execute": "execute", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "compare", _operational_continue_route, {"continue": "verify", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "verify", _operational_continue_route, {"continue": "report", "failed": "failed"}
    )
    graph.add_conditional_edges(
        "report", _operational_continue_route, {"continue": "complete", "failed": "failed"}
    )
    for terminal in ("complete", "paused", "cancelled", "failed"):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer, name="experimentforge-operational-agent")


def build_graph(
    checkpointer: SqliteSaver, runtime: ResearchRuntime | None = None
) -> CompiledStateGraph[GraphState, Any, Any, Any]:
    if runtime is not None:
        return build_operational_graph(checkpointer, runtime)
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

    def __init__(self, database: Path, runtime: ResearchRuntime | None = None) -> None:
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database, check_same_thread=False)
        migrate_control_database(self._connection)
        self._checkpointer = SqliteSaver(self._connection)
        self._checkpointer.setup()
        self.graph = build_graph(self._checkpointer, runtime)
        self._runtime_enabled = runtime is not None

    @staticmethod
    def _config(campaign_id: UUID | str) -> RunnableConfig:
        return {"configurable": {"thread_id": str(campaign_id)}}

    def start(self, state: CampaignState) -> CampaignState:
        expected = "operational" if self._runtime_enabled else "semantic"
        if state.execution_mode != expected:
            raise ValueError(
                f"campaign execution mode {state.execution_mode} requires the {expected} graph"
            )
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
