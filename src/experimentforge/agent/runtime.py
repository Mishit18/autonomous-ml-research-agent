"""Artifact-backed operations for the production research graph."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from experimentforge.data.loader import LoadedTask, load_task
from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import DatasetRef, ExperimentSpec
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import IsolatedExperimentEngine, IsolatedWorkerError
from experimentforge.providers.base import ReasoningProvider
from experimentforge.reporting.evidence import (
    EvidenceClaim,
    EvidenceReport,
    EvidenceStore,
    ReportSection,
    write_report_bundle,
)
from experimentforge.research.baselines import BaselineResult
from experimentforge.research.comparison import (
    ComparisonDecision,
    compare_results,
    result_from_mapping,
)
from experimentforge.research.diagnosis import (
    Diagnosis,
    FailureEvidence,
    diagnose_failure,
    repair_specification,
)
from experimentforge.research.planning import (
    PlanningAdvice,
    ResearchPlan,
    apply_planning_advice,
    deterministic_plan,
    planning_prompt,
    validate_research_plan,
)
from experimentforge.research.profiling import DataProfile, detect_split_overlap, profile_data

Engine = ExperimentEngine | IsolatedExperimentEngine


def _dataset_ref(entry: ManifestEntry) -> DatasetRef:
    return DatasetRef(
        suite=entry.suite,  # type: ignore[arg-type]
        task_id=entry.task_id,
        dataset_id=entry.dataset_id,
        dataset_version=entry.dataset_version,
        target=entry.target,
        task_type=entry.task_type,
        sha256=entry.source_sha256,
    )


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".runtime-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ResearchRuntime:
    """Deterministic operations whose durable interface is JSON and workspace references."""

    def __init__(
        self,
        *,
        manifest: DatasetManifest,
        cache_root: Path,
        artifact_root: Path,
        engine: Engine,
        max_splits: int = 3,
        reasoning_provider: ReasoningProvider | None = None,
        reasoning_provider_name: str = "deterministic",
    ) -> None:
        self.manifest = manifest
        self.cache_root = cache_root.resolve()
        self.artifact_root = artifact_root.resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.max_splits = max_splits
        self.reasoning_provider = reasoning_provider
        self.reasoning_provider_name = reasoning_provider_name
        if reasoning_provider is None and reasoning_provider_name != "deterministic":
            raise ValueError("a named reasoning provider requires a provider instance")
        if reasoning_provider is not None and reasoning_provider_name == "deterministic":
            raise ValueError("a provider instance requires a non-deterministic provider name")
        if engine.workspace_root != (self.artifact_root / "workspaces").resolve():
            raise ValueError("runtime engine must publish beneath artifact_root/workspaces")

    def _entry(self, task_id: int) -> ManifestEntry:
        matches = [entry for entry in self.manifest.entries if entry.task_id == task_id]
        if len(matches) != 1:
            raise ValueError(f"task {task_id} does not resolve to exactly one manifest entry")
        return matches[0]

    def _task(self, state: dict[str, Any]) -> LoadedTask:
        return load_task(self._entry(int(state["task_id"])), self.cache_root)

    def _campaign(self, state: dict[str, Any]) -> tuple[str, Path]:
        relative = f"campaigns/{state['campaign_id']}"
        path = (self.artifact_root / relative).resolve()
        if not path.is_relative_to(self.artifact_root):
            raise ValueError("campaign path escapes artifact root")
        path.mkdir(parents=True, exist_ok=True)
        return relative, path

    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.artifact_root).as_posix()

    def _read_result(self, reference: str) -> BaselineResult:
        path = (self.artifact_root / reference).resolve()
        if not path.is_relative_to(self.artifact_root) or not path.is_file():
            raise ValueError(f"result reference is missing or unsafe: {reference}")
        return result_from_mapping(json.loads(path.read_text(encoding="utf-8")))

    def profile(self, state: dict[str, Any]) -> dict[str, Any]:
        _relative, campaign = self._campaign(state)
        output = campaign / "profile.json"
        if output.is_file():
            DataProfile.model_validate_json(output.read_text(encoding="utf-8"))
        else:
            task = self._task(state)
            result = profile_data(task.features, task.target, task.entry.task_type)
            _atomic_json(output, result.model_dump(mode="json"))
        return {"profile_ref": self._relative(output)}

    def leakage(self, state: dict[str, Any]) -> dict[str, Any]:
        _relative, campaign = self._campaign(state)
        output = campaign / "leakage-profile.json"
        if output.is_file():
            DataProfile.model_validate_json(output.read_text(encoding="utf-8"))
        else:
            source = self.artifact_root / str(state["profile_ref"])
            profile = DataProfile.model_validate_json(source.read_text(encoding="utf-8"))
            task = self._task(state)
            findings = list(profile.findings)
            seen = {
                (finding.kind, json.dumps(finding.evidence, sort_keys=True))
                for finding in findings
            }
            for split in task.splits:
                finding = detect_split_overlap(
                    task.features, split.train_indices, split.test_indices
                )
                if finding is None:
                    continue
                identity = (finding.kind, json.dumps(finding.evidence, sort_keys=True))
                if identity not in seen:
                    findings.append(finding)
                    seen.add(identity)
            updated = profile.model_copy(update={"findings": tuple(findings)})
            _atomic_json(output, updated.model_dump(mode="json"))
        return {"profile_ref": self._relative(output)}

    def baselines(self, state: dict[str, Any]) -> dict[str, Any]:
        budget = int(state["budget"]["max_experiments"])
        used = int(state.get("experiments_used", 0))
        if used + 2 > budget:
            raise RuntimeError("baseline execution would exceed experiment budget")
        task = self._task(state)
        campaign_relative, _campaign = self._campaign(state)
        references: list[str] = []
        for family in ("dummy", "linear"):
            workspace = f"{campaign_relative}/baseline-{family}"
            run_path = self.engine.workspace_root / workspace / "run.json"
            if run_path.is_file():
                self.engine.verify_workspace(workspace)
            else:
                spec = ExperimentSpec(
                    dataset=_dataset_ref(task.entry),
                    primary_metric=(
                        "rmse"
                        if task.entry.task_type.value == "regression"
                        else "roc_auc"
                        if task.entry.classes == 2
                        else "log_loss"
                    ),
                    model_family=family,
                    workspace=workspace,
                )
                self.engine.execute(spec, task, max_splits=self.max_splits)
            references.append(
                self._relative(self.engine.workspace_root / workspace / "result.json")
            )
        return {"baseline_refs": references, "experiments_used": used + 2}

    def hypothesize(self, state: dict[str, Any]) -> dict[str, Any]:
        campaign_relative, campaign = self._campaign(state)
        output = campaign / "hypotheses.json"
        draft_path = campaign / "draft-plan.json"
        if draft_path.is_file():
            plan = ResearchPlan.model_validate_json(draft_path.read_text(encoding="utf-8"))
        else:
            task = self._task(state)
            profile = DataProfile.model_validate_json(
                (self.artifact_root / str(state["profile_ref"])).read_text(encoding="utf-8")
            )
            baselines = tuple(self._read_result(item) for item in state["baseline_refs"])
            template = deterministic_plan(
                dataset=_dataset_ref(task.entry),
                profile=profile,
                baselines=baselines,
                campaign_workspace=campaign_relative,
                max_splits=self.max_splits,
            )
            plan = template
            if self.reasoning_provider is not None:
                advice_path = campaign / "planning-advice.json"
                if advice_path.is_file():
                    advice = PlanningAdvice.model_validate_json(
                        advice_path.read_text(encoding="utf-8")
                    )
                else:
                    advice = self.reasoning_provider.complete(
                        planning_prompt(profile=profile, baselines=baselines, template=template),
                        PlanningAdvice,
                    )
                    _atomic_json(advice_path, advice.model_dump(mode="json"))
                plan = apply_planning_advice(template, advice)
            _atomic_json(draft_path, plan.model_dump(mode="json"))
        if not output.is_file():
            _atomic_json(
                output,
                {
                    "hypotheses": [item.model_dump(mode="json") for item in plan.hypotheses],
                    "reasoning_provider": self.reasoning_provider_name,
                    "executable_plan_source": "deterministic_policy_compiler",
                },
            )
        return {
            "hypotheses_ref": self._relative(output),
            "candidate_specs": [item.spec.model_dump(mode="json") for item in plan.experiments],
        }

    def plan(self, state: dict[str, Any]) -> dict[str, Any]:
        campaign_relative, campaign = self._campaign(state)
        draft = ResearchPlan.model_validate_json(
            (campaign / "draft-plan.json").read_text(encoding="utf-8")
        )
        profile = DataProfile.model_validate_json(
            (self.artifact_root / str(state["profile_ref"])).read_text(encoding="utf-8")
        )
        task = self._task(state)
        validation = validate_research_plan(
            draft,
            dataset=_dataset_ref(task.entry),
            profile=profile,
            remaining_experiments=(
                int(state["budget"]["max_experiments"])
                - int(state.get("experiments_used", 0))
            ),
            campaign_workspace=campaign_relative,
        )
        output = campaign / "plan.json"
        if not output.is_file():
            _atomic_json(
                output,
                {
                    "plan": draft.model_dump(mode="json"),
                    "validation": validation.model_dump(mode="json"),
                },
            )
        return {
            "plan_ref": self._relative(output),
            "exceptional_action": validation.requires_approval,
        }

    def execute_one(self, state: dict[str, Any]) -> dict[str, Any]:
        index = int(state.get("next_experiment_index", 0))
        specs = [ExperimentSpec.model_validate(item) for item in state["candidate_specs"]]
        if index >= len(specs):
            return {"experiment_succeeded": True}
        used = int(state.get("experiments_used", 0))
        if used >= int(state["budget"]["max_experiments"]):
            raise RuntimeError("experiment budget exhausted before candidate execution")
        spec = specs[index]
        task = self._task(state)
        try:
            run_path = self.engine.workspace_root / spec.workspace / "run.json"
            if run_path.is_file():
                self.engine.verify_workspace(spec.workspace)
            else:
                self.engine.execute(spec, task, max_splits=self.max_splits)
            reference = self._relative(
                self.engine.workspace_root / spec.workspace / "result.json"
            )
            return {
                "experiment_succeeded": True,
                "experiments_used": used + 1,
                "experiment_refs": [*state.get("experiment_refs", []), reference],
                "next_experiment_index": index + 1,
                "failure_ref": None,
                "diagnosis_ref": None,
            }
        except Exception as error:
            if isinstance(error, IsolatedWorkerError):
                evidence = FailureEvidence(
                    error_type=type(error).__name__,
                    message=str(error),
                    exit_code=error.outcome.exit_code,
                    timed_out=error.outcome.timed_out,
                )
            else:
                evidence = FailureEvidence(error_type=type(error).__name__, message=str(error))
            _relative, campaign = self._campaign(state)
            output = campaign / f"failure-{index:02d}-{int(state.get('repairs_used', 0)):02d}.json"
            _atomic_json(output, evidence.model_dump(mode="json"))
            return {
                "experiment_succeeded": False,
                "experiments_used": used + 1,
                "failure_ref": self._relative(output),
                "failure_history": [
                    *state.get("failure_history", []),
                    self._relative(output),
                ],
            }

    def diagnose(self, state: dict[str, Any]) -> dict[str, Any]:
        evidence = FailureEvidence.model_validate_json(
            (self.artifact_root / str(state["failure_ref"])).read_text(encoding="utf-8")
        )
        diagnosis = diagnose_failure(evidence)
        _relative, campaign = self._campaign(state)
        output = campaign / f"diagnosis-{int(state['next_experiment_index']):02d}.json"
        _atomic_json(output, diagnosis.model_dump(mode="json"))
        return {
            "diagnosis_ref": self._relative(output),
            "diagnosis_history": [
                *state.get("diagnosis_history", []),
                self._relative(output),
            ],
            "last_failure_repairable": diagnosis.repairable,
        }

    def repair(self, state: dict[str, Any]) -> dict[str, Any]:
        used = int(state.get("repairs_used", 0))
        if used >= int(state["budget"]["max_repairs"]):
            raise RuntimeError("repair budget exhausted")
        diagnosis = Diagnosis.model_validate_json(
            (self.artifact_root / str(state["diagnosis_ref"])).read_text(encoding="utf-8")
        )
        if not diagnosis.repairable:
            raise RuntimeError("failure is not repairable")
        index = int(state["next_experiment_index"])
        specs = [ExperimentSpec.model_validate(item) for item in state["candidate_specs"]]
        repaired = repair_specification(specs[index], diagnosis)
        payload = repaired.model_dump(mode="json")
        payload["experiment_id"] = str(uuid4())
        payload["workspace"] = f"{repaired.workspace}-repair-{used + 1}"
        specs[index] = ExperimentSpec.model_validate(payload)
        _relative, campaign = self._campaign(state)
        output = campaign / f"repair-{index:02d}-{used + 1:02d}.json"
        _atomic_json(output, specs[index].model_dump(mode="json"))
        return {
            "candidate_specs": [item.model_dump(mode="json") for item in specs],
            "repairs_used": used + 1,
            "repair_history": [*state.get("repair_history", []), self._relative(output)],
        }

    def compare(self, state: dict[str, Any]) -> dict[str, Any]:
        baseline = self._read_result(state["baseline_refs"][1])
        candidates = [self._read_result(item) for item in state["experiment_refs"]]
        comparisons = [compare_results(baseline, candidate) for candidate in candidates]
        eligible = [
            (comparison.oriented_mean_delta, candidate, reference)
            for comparison, candidate, reference in zip(
                comparisons, candidates, state["experiment_refs"], strict=True
            )
            if comparison.decision == ComparisonDecision.CHALLENGER
        ]
        if eligible:
            _delta, champion, champion_ref = max(eligible, key=lambda item: item[0])
        else:
            champion, champion_ref = baseline, state["baseline_refs"][1]
        marker = "/result.json"
        if not champion_ref.startswith("workspaces/") or not champion_ref.endswith(marker):
            raise ValueError("champion result reference is not a workspace result")
        champion_workspace = champion_ref[len("workspaces/") : -len(marker)]
        _relative, campaign = self._campaign(state)
        output = campaign / "comparison.json"
        _atomic_json(
            output,
            {
                "baseline": asdict(baseline),
                "candidates": [asdict(item) for item in candidates],
                "comparisons": [item.model_dump(mode="json") for item in comparisons],
                "champion_family": champion.model_family,
                "champion_workspace": champion_workspace,
            },
        )
        return {
            "comparison_ref": self._relative(output),
            "champion_workspace": champion_workspace,
            "champion_selected": True,
        }

    def verify(self, state: dict[str, Any]) -> dict[str, Any]:
        source = str(state["champion_workspace"])
        campaign_relative, _campaign = self._campaign(state)
        replay_workspace = f"{campaign_relative}/replay-champion"
        replay_path = self.engine.workspace_root / replay_workspace / "replay.json"
        if replay_path.is_file():
            self.engine.verify_workspace(source)
            self.engine.verify_workspace(replay_workspace)
            replay = json.loads(replay_path.read_text(encoding="utf-8"))
        else:
            replay = self.engine.replay(
                source,
                replay_workspace,
                self._task(state),
                max_splits=self.max_splits,
            ).model_dump(mode="json")
        if not replay["agreement"]:
            raise RuntimeError("champion replay differs from selected source")
        return {"replay_ref": self._relative(replay_path), "replay_verified": True}

    def report(self, state: dict[str, Any]) -> dict[str, Any]:
        _campaign_relative, campaign = self._campaign(state)
        destination = campaign / "report"
        if (destination / "report.json").is_file():
            return {"report_ref": self._relative(destination / "report.md")}
        store = EvidenceStore(self.artifact_root)
        citations = (
            store.cite("E001", str(state["profile_ref"]), "Profile and leakage evidence"),
            store.cite("E002", state["baseline_refs"][1], "Fixed linear baseline result"),
            store.cite("E003", str(state["comparison_ref"]), "Paired champion comparison"),
            store.cite("E004", str(state["replay_ref"]), "Exact champion replay result"),
        )
        comparison = json.loads(
            (self.artifact_root / str(state["comparison_ref"])).read_text(encoding="utf-8")
        )
        replay = json.loads(
            (self.artifact_root / str(state["replay_ref"])).read_text(encoding="utf-8")
        )
        report = EvidenceReport(
            title=f"ExperimentForge research report: task {state['task_id']}",
            task_id=int(state["task_id"]),
            report_kind="research_report",
            citations=citations,
            claims=(
                EvidenceClaim(
                    claim_id="C001",
                    text=(
                        f"The fixed baseline and bounded candidates were evaluated on "
                        f"the same official folds; {comparison['champion_family']} was selected."
                    ),
                    citation_ids=("E002", "E003"),
                ),
                EvidenceClaim(
                    claim_id="C002",
                    text=(
                        f"Champion replay agreement was {replay['agreement']} with maximum "
                        f"absolute score delta {replay['max_absolute_delta']}."
                    ),
                    citation_ids=("E004",),
                ),
                EvidenceClaim(
                    claim_id="C003",
                    text=(
                        "Structural leakage findings and dataset profile remain attached "
                        "for review."
                    ),
                    citation_ids=("E001",),
                ),
            ),
            sections=(
                ReportSection(heading="Selection", claim_ids=("C001",)),
                ReportSection(heading="Reproducibility", claim_ids=("C002",)),
                ReportSection(heading="Data review", claim_ids=("C003",)),
            ),
            limitations=(
                "Results cover the pinned task and evaluated official folds only.",
                "Champion selection is not production deployment approval.",
            ),
        )
        write_report_bundle(report, store, destination)
        return {"report_ref": self._relative(destination / "report.md")}
