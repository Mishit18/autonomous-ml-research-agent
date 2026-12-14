"""Closed tool policy used by graph nodes."""

from __future__ import annotations

from typing import Literal, get_args

ToolName = Literal[
    "profile_dataset",
    "detect_leakage",
    "run_baseline",
    "generate_hypotheses",
    "validate_plan",
    "execute_isolated",
    "diagnose_failure",
    "repair_plan",
    "compare_candidates",
    "replay_champion",
    "write_report",
]

ALLOWED_TOOLS = frozenset(get_args(ToolName))


class ToolAuthorizationError(RuntimeError):
    """Raised before an unknown tool can be dispatched."""


def authorize_tool(name: str) -> ToolName:
    if name not in ALLOWED_TOOLS:
        raise ToolAuthorizationError(f"tool is not allowlisted: {name}")
    return name  # type: ignore[return-value]
