"""Deterministic failure diagnosis and narrowly allowlisted plan repair."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from experimentforge.domain.models import ExperimentSpec


class FailureCategory(StrEnum):
    TIMEOUT = "timeout"
    MEMORY = "memory"
    CONVERGENCE = "convergence"
    NUMERICAL = "numerical"
    DATA_CONTRACT = "data_contract"
    POLICY = "policy"
    UNKNOWN = "unknown"


class RepairAction(StrEnum):
    REDUCE_COMPLEXITY = "reduce_complexity"
    STABILIZE_NUMERICS = "stabilize_numerics"
    NONE = "none"


class FailureEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    error_type: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=2_000)
    exit_code: int | None = None
    timed_out: bool = False


class Diagnosis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    category: FailureCategory
    repairable: bool
    action: RepairAction
    confidence: float = Field(ge=0, le=1)
    matched_evidence: tuple[str, ...]


def diagnose_failure(evidence: FailureEvidence) -> Diagnosis:
    text = f"{evidence.error_type} {evidence.message}".casefold()
    if evidence.timed_out or evidence.exit_code == 124 or "timeout" in text or "timed out" in text:
        return Diagnosis(
            category=FailureCategory.TIMEOUT,
            repairable=True,
            action=RepairAction.REDUCE_COMPLEXITY,
            confidence=0.99,
            matched_evidence=("timeout_signal",),
        )
    if evidence.exit_code == 137 or any(
        token in text for token in ("out of memory", "memoryerror", "cannot allocate", "oom")
    ):
        return Diagnosis(
            category=FailureCategory.MEMORY,
            repairable=True,
            action=RepairAction.REDUCE_COMPLEXITY,
            confidence=0.98,
            matched_evidence=("memory_signal",),
        )
    if any(token in text for token in ("convergencewarning", "failed to converge")):
        return Diagnosis(
            category=FailureCategory.CONVERGENCE,
            repairable=True,
            action=RepairAction.STABILIZE_NUMERICS,
            confidence=0.95,
            matched_evidence=("convergence_signal",),
        )
    if any(token in text for token in ("nan", "infinity", "non-finite", "singular")):
        return Diagnosis(
            category=FailureCategory.NUMERICAL,
            repairable=True,
            action=RepairAction.STABILIZE_NUMERICS,
            confidence=0.9,
            matched_evidence=("numerical_signal",),
        )
    if any(token in text for token in ("dataset", "schema", "checksum", "target", "split")):
        return Diagnosis(
            category=FailureCategory.DATA_CONTRACT,
            repairable=False,
            action=RepairAction.NONE,
            confidence=0.95,
            matched_evidence=("data_contract_signal",),
        )
    if any(token in text for token in ("policy", "unauthorized", "allowlist", "workspace escapes")):
        return Diagnosis(
            category=FailureCategory.POLICY,
            repairable=False,
            action=RepairAction.NONE,
            confidence=0.99,
            matched_evidence=("policy_signal",),
        )
    return Diagnosis(
        category=FailureCategory.UNKNOWN,
        repairable=False,
        action=RepairAction.NONE,
        confidence=0.5,
        matched_evidence=(),
    )


def repair_specification(spec: ExperimentSpec, diagnosis: Diagnosis) -> ExperimentSpec:
    if not diagnosis.repairable or diagnosis.action == RepairAction.NONE:
        return spec
    parameters = dict(spec.model_parameters)
    if diagnosis.action == RepairAction.REDUCE_COMPLEXITY:
        for key, minimum in (
            ("n_estimators", 10),
            ("max_iter", 10),
            ("max_epochs", 1),
            ("hidden_width", 8),
            ("batch_size", 8),
        ):
            value = parameters.get(key)
            if isinstance(value, int):
                parameters[key] = max(minimum, value // 2)
        hidden_layers = parameters.get("hidden_layers")
        if isinstance(hidden_layers, int):
            parameters["hidden_layers"] = max(1, hidden_layers - 1)
    elif diagnosis.action == RepairAction.STABILIZE_NUMERICS:
        if spec.model_family == "linear":
            regularization = parameters.get("regularization", 1.0)
            if not isinstance(regularization, (int, float)):
                regularization = 1.0
            parameters["regularization"] = min(1_000.0, max(1.0, float(regularization)) * 10)
        else:
            learning_rate = parameters.get("learning_rate")
            if isinstance(learning_rate, (int, float)):
                parameters["learning_rate"] = max(1e-5, float(learning_rate) / 2)
    payload = spec.model_dump(mode="json")
    payload["model_parameters"] = parameters
    payload["scale_numeric"] = True
    return ExperimentSpec.model_validate(payload)
