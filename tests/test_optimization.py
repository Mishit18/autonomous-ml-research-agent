from pathlib import Path
from typing import Any

from experimentforge.domain.models import ExperimentSpec
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.optimization.study import OptunaStudyRunner, StudyBudget
from tests.test_execution_engine import loaded_task, specification


class FakeTracker:
    def __init__(self) -> None:
        self.parent_started = 0
        self.parent_finished = 0
        self.child_parents: list[str | None] = []

    def start_parent(self, _name: str, _tags: dict[str, str]) -> str:
        self.parent_started += 1
        return "parent-1"

    def finish_parent(
        self, _run_id: str, _status: str, _metrics: dict[str, float] | None = None
    ) -> None:
        self.parent_finished += 1

    def log_completed(
        self,
        _spec: ExperimentSpec,
        _record: Any,
        _workspace: Path,
        parent_run_id: str | None = None,
    ) -> str:
        self.child_parents.append(parent_run_id)
        return "child-1"

    def log_failed(
        self,
        _spec: ExperimentSpec,
        _error: Exception,
        _workspace: Path,
        _parent_run_id: str | None = None,
    ) -> str:
        return "failed-child"


def test_bounded_study_is_deterministic_and_resumable(tmp_path: Path) -> None:
    base_payload = specification("study", "linear").model_dump(mode="json")
    base_payload["model_parameters"] = {}
    base = ExperimentSpec.model_validate(base_payload)
    runner = OptunaStudyRunner(ExperimentEngine(tmp_path))
    budget = StudyBudget(max_trials=2, timeout_seconds=30, max_splits=1, seed=7)
    first = runner.run(base, loaded_task(), budget)
    resumed = runner.run(base, loaded_task(), budget)
    assert first.completed_trials == 2
    assert resumed.completed_trials == 2
    assert first.best_trial == resumed.best_trial
    assert (tmp_path / "study" / "study.json").is_file()
    try:
        runner.run(
            base,
            loaded_task(),
            StudyBudget(max_trials=3, timeout_seconds=30, max_splits=1, seed=7),
        )
    except ValueError as error:
        assert "locked study budget" in str(error)
    else:
        raise AssertionError("resume accepted an expanded trial budget")


def test_study_rejects_family_without_search_space(tmp_path: Path) -> None:
    runner = OptunaStudyRunner(ExperimentEngine(tmp_path))
    try:
        runner.run(specification("dummy", "dummy"), loaded_task(), StudyBudget(max_trials=1))
    except ValueError as error:
        assert "unavailable" in str(error)
    else:
        raise AssertionError("dummy optimization was accepted")


def test_study_tracks_parent_and_child_relationship(tmp_path: Path) -> None:
    tracker = FakeTracker()
    base_payload = specification("tracked-study", "linear").model_dump(mode="json")
    base_payload["model_parameters"] = {}
    base = ExperimentSpec.model_validate(base_payload)
    runner = OptunaStudyRunner(ExperimentEngine(tmp_path, tracker))
    runner.run(base, loaded_task(), StudyBudget(max_trials=1, timeout_seconds=30, max_splits=1))
    assert tracker.parent_started == 1
    assert tracker.parent_finished == 1
    assert tracker.child_parents == ["parent-1"]
