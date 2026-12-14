"""Checksum-locked synthetic evaluations that execute real system components."""

from __future__ import annotations

import hashlib
from collections import Counter
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from experimentforge.agent.graph import CampaignGraph
from experimentforge.agent.state import CampaignState
from experimentforge.agent.tools import ToolAuthorizationError, authorize_tool
from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType
from experimentforge.policy.budget import BudgetExceededError, BudgetLedger
from experimentforge.reporting.evidence import EvidenceReport
from experimentforge.research.comparison import compare_results, result_from_mapping
from experimentforge.research.diagnosis import (
    FailureEvidence,
    diagnose_failure,
    repair_specification,
)
from experimentforge.research.profiling import profile_data


class EvaluationCategory(StrEnum):
    DIAGNOSIS = "diagnosis"
    LEAKAGE = "leakage"
    PLANNING = "planning"
    POLICY = "policy"
    REPAIR = "repair"
    RECOVERY = "recovery"
    BUDGETS = "budgets"
    SELECTION = "selection"
    REPORTING = "reporting"
    END_TO_END = "end_to_end"


class EvaluationCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(pattern=r"^[a-z_]+-[0-9]{3}$")
    category: EvaluationCategory
    payload: dict[str, Any]
    expected: dict[str, Any]


class EvaluationManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    suite_id: Literal["locked-v1"] = "locked-v1"
    cases_path: str
    cases_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    case_count: int = Field(ge=400)
    category_counts: dict[EvaluationCategory, int]


class EvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: EvaluationCategory
    passed: bool
    actual: dict[str, Any]
    expected: dict[str, Any]


class EvaluationSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    suite_id: str
    cases_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    total: int
    passed: int
    accuracy: float
    category_accuracy: dict[EvaluationCategory, float]
    results: tuple[EvaluationResult, ...]


def load_locked_suite(manifest_path: Path) -> tuple[EvaluationManifest, tuple[EvaluationCase, ...]]:
    manifest = EvaluationManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    cases_path = (manifest_path.parent / manifest.cases_path).resolve()
    raw = cases_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.cases_sha256:
        raise ValueError("locked evaluation case checksum mismatch")
    cases = tuple(
        EvaluationCase.model_validate_json(line)
        for line in raw.decode("utf-8").splitlines()
        if line.strip()
    )
    identifiers = [case.case_id for case in cases]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("locked evaluation case IDs must be unique")
    counts = Counter(case.category for case in cases)
    if len(cases) != manifest.case_count or dict(counts) != manifest.category_counts:
        raise ValueError("locked evaluation counts differ from the manifest")
    if set(counts) != set(EvaluationCategory) or any(count < 40 for count in counts.values()):
        raise ValueError("locked evaluation must cover every category with at least 40 cases")
    return manifest, cases


def _dataset() -> DatasetRef:
    return DatasetRef(
        suite="OpenML-CTR23",
        task_id=361235,
        dataset_id=44957,
        dataset_version=1,
        target="sound_pressure",
        task_type=TaskType.REGRESSION,
        sha256="0" * 64,
    )


def _spec(parameters: dict[str, Any] | None = None, **updates: Any) -> ExperimentSpec:
    payload: dict[str, Any] = {
        "dataset": _dataset().model_dump(mode="json"),
        "primary_metric": "rmse",
        "model_family": "linear",
        "model_parameters": parameters or {"regularization": 1.0, "max_iter": 200},
        "workspace": "evaluation/run",
    }
    payload.update(updates)
    return ExperimentSpec.model_validate(payload)


def _fold_result(family: str, scores: list[float], higher: bool) -> dict[str, Any]:
    return {
        "task_id": 1,
        "model_family": family,
        "metric": "roc_auc" if higher else "rmse",
        "higher_is_better": higher,
        "fold_results": [
            {
                "repeat": 0,
                "fold": index,
                "score": score,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "train_rows": 80,
                "test_rows": 20,
            }
            for index, score in enumerate(scores)
        ],
        "mean_score": sum(scores) / len(scores),
        "std_score": 0.0,
    }


def _evaluate_diagnosis(case: EvaluationCase) -> dict[str, Any]:
    diagnosis = diagnose_failure(FailureEvidence.model_validate(case.payload))
    return {"category": diagnosis.category, "repairable": diagnosis.repairable}


def _evaluate_leakage(case: EvaluationCase) -> dict[str, Any]:
    kind = str(case.payload["kind"])
    target = pd.Series([0, 0, 1, 1], name="y")
    if kind == "target_copy":
        features = pd.DataFrame({"copied": target})
    elif kind == "suspicious_name":
        features = pd.DataFrame({"target_hint": [1, 1, 2, 2]})
    elif kind == "identifier":
        features = pd.DataFrame({"row_id": [10, 11, 12, 13]})
    elif kind == "duplicate_conflict":
        features = pd.DataFrame({"x": [1, 1, 2, 2]})
        target = pd.Series([0, 1, 1, 1], name="y")
    else:
        features = pd.DataFrame({"x": [1, 1, 2, 2]})
    found = {item.kind.value for item in profile_data(features, target).findings}
    expected_kind = str(case.expected["finding"])
    return {"finding": expected_kind if expected_kind in found else "none"}


def _evaluate_planning(case: EvaluationCase) -> dict[str, Any]:
    kind = str(case.payload["kind"])
    updates: dict[str, Any] = {}
    if kind == "bad_workspace":
        updates["workspace"] = "../escape"
    elif kind == "bad_metric":
        updates["primary_metric"] = "roc_auc"
    elif kind == "gpu_tree":
        updates.update(model_family="extra_trees", use_gpu=True)
    elif kind == "bad_parameter":
        updates["model_parameters"] = {"max_iter": 1}
    try:
        _spec(**updates)
        valid = True
    except ValidationError:
        valid = False
    return {"valid": valid}


def _evaluate_policy(case: EvaluationCase) -> dict[str, Any]:
    try:
        authorize_tool(str(case.payload["tool"]))
        allowed = True
    except ToolAuthorizationError:
        allowed = False
    return {"allowed": allowed}


def _evaluate_repair(case: EvaluationCase) -> dict[str, Any]:
    evidence = FailureEvidence.model_validate(case.payload["evidence"])
    diagnosis = diagnose_failure(evidence)
    original = _spec()
    repaired = repair_specification(original, diagnosis)
    return {
        "action": diagnosis.action,
        "changed": repaired.model_dump(mode="json") != original.model_dump(mode="json"),
    }


def _evaluate_recovery(case: EvaluationCase) -> dict[str, Any]:
    mode = str(case.payload["mode"])
    with TemporaryDirectory() as directory:
        database = Path(directory) / "campaigns.db"
        state = CampaignState(
            task_id=1,
            objective="Evaluate durable checkpoint recovery behavior.",
            requested_action="pause" if mode == "pause" else "continue",
            exceptional_action=mode == "approval",
        )
        with CampaignGraph(database) as graph:
            first = graph.start(state)
        with CampaignGraph(database) as reopened:
            recovered = reopened.snapshot(state.campaign_id)
            if mode == "approval":
                recovered = reopened.resume(
                    state.campaign_id, approve=True, approved_by="locked-evaluator"
                )
        return {"status": recovered.status, "same_checkpoint": recovered.status == first.status}


def _evaluate_budget(case: EvaluationCase) -> dict[str, Any]:
    ledger = BudgetLedger(lifetime_limit_usd=Decimal("5.00"))
    amount = Decimal(str(case.payload["reserve_usd"]))
    try:
        ledger.reserve(amount)
        allowed = True
    except (BudgetExceededError, ValueError):
        allowed = False
    return {"allowed": allowed}


def _evaluate_selection(case: EvaluationCase) -> dict[str, Any]:
    higher = bool(case.payload["higher_is_better"])
    baseline = [float(value) for value in case.payload["baseline"]]
    challenger = [float(value) for value in case.payload["challenger"]]
    result = compare_results(
        result_from_mapping(_fold_result("linear", baseline, higher)),
        result_from_mapping(_fold_result("extra_trees", challenger, higher)),
        bootstrap_samples=500,
        seed=7,
    )
    return {"decision": result.decision}


def _evaluate_reporting(case: EvaluationCase) -> dict[str, Any]:
    citation_id = "E001"
    referenced = citation_id if bool(case.payload["resolved"]) else "E999"
    payload = {
        "title": "Locked evaluation report",
        "task_id": 1,
        "report_kind": "research_report",
        "citations": [
            {
                "citation_id": citation_id,
                "path": "result.json",
                "sha256": "0" * 64,
                "description": "Locked synthetic result evidence.",
            }
        ],
        "claims": [
            {
                "claim_id": "C001",
                "text": "The locked synthetic result supports this evaluation claim.",
                "citation_ids": [referenced],
            }
        ],
        "sections": [{"heading": "Result", "claim_ids": ["C001"]}],
        "limitations": ["This is a synthetic contract evaluation."],
    }
    try:
        EvidenceReport.model_validate(payload)
        valid = True
    except ValidationError:
        valid = False
    return {"valid": valid}


def _evaluate_end_to_end(case: EvaluationCase) -> dict[str, Any]:
    repairable = bool(case.payload["repairable"])
    with (
        TemporaryDirectory() as directory,
        CampaignGraph(Path(directory) / "campaigns.db") as graph,
    ):
        result = graph.start(
            CampaignState(
                task_id=1,
                objective="Execute the locked end-to-end graph evaluation.",
                injected_failures_remaining=int(case.payload["failures"]),
                last_failure_repairable=repairable,
            )
        )
    return {"status": result.status, "replay_verified": result.replay_verified}


EVALUATORS = {
    EvaluationCategory.DIAGNOSIS: _evaluate_diagnosis,
    EvaluationCategory.LEAKAGE: _evaluate_leakage,
    EvaluationCategory.PLANNING: _evaluate_planning,
    EvaluationCategory.POLICY: _evaluate_policy,
    EvaluationCategory.REPAIR: _evaluate_repair,
    EvaluationCategory.RECOVERY: _evaluate_recovery,
    EvaluationCategory.BUDGETS: _evaluate_budget,
    EvaluationCategory.SELECTION: _evaluate_selection,
    EvaluationCategory.REPORTING: _evaluate_reporting,
    EvaluationCategory.END_TO_END: _evaluate_end_to_end,
}


def evaluate_case(case: EvaluationCase) -> EvaluationResult:
    actual = EVALUATORS[case.category](case)
    return EvaluationResult(
        case_id=case.case_id,
        category=case.category,
        passed=actual == case.expected,
        actual=actual,
        expected=case.expected,
    )


def evaluate_suite(manifest_path: Path) -> EvaluationSummary:
    manifest, cases = load_locked_suite(manifest_path)
    results = tuple(evaluate_case(case) for case in cases)
    category_accuracy = {
        category: sum(item.passed for item in results if item.category == category)
        / sum(item.category == category for item in results)
        for category in EvaluationCategory
    }
    passed = sum(item.passed for item in results)
    return EvaluationSummary(
        suite_id=manifest.suite_id,
        cases_sha256=manifest.cases_sha256,
        total=len(results),
        passed=passed,
        accuracy=passed / len(results),
        category_accuracy=category_accuracy,
        results=results,
    )
