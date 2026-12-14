"""Tracking contract kept independent from a concrete backend."""

from pathlib import Path
from typing import Any, Protocol

from experimentforge.domain.models import ExperimentSpec


class RunTracker(Protocol):
    def log_completed(
        self,
        spec: ExperimentSpec,
        record: Any,
        workspace: Path,
        parent_run_id: str | None = None,
    ) -> str: ...

    def log_failed(
        self,
        spec: ExperimentSpec,
        error: Exception,
        workspace: Path,
        parent_run_id: str | None = None,
    ) -> str: ...

    def start_parent(self, name: str, tags: dict[str, str]) -> str: ...

    def finish_parent(
        self, run_id: str, status: str, metrics: dict[str, float] | None = None
    ) -> None: ...
