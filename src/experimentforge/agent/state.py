"""Versioned typed state and audit contracts for the research graph."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class GraphBudget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_experiments: Annotated[int, Field(ge=1, le=200)] = 30
    max_repairs: Annotated[int, Field(ge=0, le=3)] = 2
    max_graph_steps: Annotated[int, Field(ge=10, le=200)] = 50


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence: Annotated[int, Field(ge=1)]
    timestamp: datetime
    node: str
    action: str
    outcome: Literal["allowed", "denied", "completed", "paused", "cancelled"]
    detail: str


class CampaignState(BaseModel):
    """Serializable public state; all graph updates are validated through this model."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    campaign_id: UUID = Field(default_factory=uuid4)
    task_id: Annotated[int, Field(gt=0)]
    objective: Annotated[str, Field(min_length=10, max_length=500)]
    status: Literal[
        "created", "running", "paused", "cancelled", "failed", "completed"
    ] = "created"
    phase: str = "created"
    requested_action: Literal["continue", "pause", "cancel"] = "continue"
    budget: GraphBudget = Field(default_factory=GraphBudget)
    graph_steps_used: int = 0
    experiments_used: int = 0
    repairs_used: int = 0
    completed_nodes: list[str] = Field(default_factory=list)
    audit_events: list[AuditEvent] = Field(default_factory=list)
    exceptional_action: bool = False
    approval_required: bool = False
    approval_granted: bool = False
    approval_granted_by: Annotated[str | None, Field(min_length=3, max_length=200)] = None
    injected_failures_remaining: int = 0
    last_failure_repairable: bool = True
    experiment_succeeded: bool | None = None
    champion_selected: bool = False
    replay_verified: bool = False
    report_ref: str | None = None

    def graph_payload(self) -> dict[str, object]:
        return self.model_dump(mode="json")


def audit_event(
    state: dict[str, object],
    *,
    node: str,
    action: str,
    outcome: Literal["allowed", "denied", "completed", "paused", "cancelled"],
    detail: str,
) -> dict[str, object]:
    existing = list(cast(list[object], state.get("audit_events", [])))
    event = AuditEvent(
        sequence=len(existing) + 1,
        timestamp=datetime.now(UTC),
        node=node,
        action=action,
        outcome=outcome,
        detail=detail,
    )
    return event.model_dump(mode="json")
