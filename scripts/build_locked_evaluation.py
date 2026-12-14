"""Deterministically build the committed locked-v1 synthetic evaluation corpus."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from experimentforge.agent.tools import ALLOWED_TOOLS
from experimentforge.evaluation.suite import EvaluationCase, EvaluationCategory

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "evaluation"


def case(
    category: EvaluationCategory,
    index: int,
    payload: dict[str, Any],
    expected: dict[str, Any],
) -> EvaluationCase:
    return EvaluationCase(
        case_id=f"{category.value}-{index:03d}",
        category=category,
        payload=payload,
        expected=expected,
    )


def build_cases() -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    diagnosis_variants = [
        (
            {"error_type": "TimeoutError", "message": "trial timed out", "timed_out": True},
            "timeout",
            True,
        ),
        (
            {"error_type": "MemoryError", "message": "out of memory", "exit_code": 137},
            "memory",
            True,
        ),
        (
            {"error_type": "ConvergenceWarning", "message": "failed to converge"},
            "convergence",
            True,
        ),
        ({"error_type": "ValueError", "message": "non-finite NaN input"}, "numerical", True),
        (
            {"error_type": "SchemaError", "message": "dataset checksum mismatch"},
            "data_contract",
            False,
        ),
        ({"error_type": "PolicyError", "message": "unauthorized tool"}, "policy", False),
        ({"error_type": "RuntimeError", "message": "unclassified failure"}, "unknown", False),
    ]
    leakage_variants = [
        ("target_copy", "target_copy"),
        ("suspicious_name", "suspicious_name"),
        ("identifier", "identifier"),
        ("duplicate_conflict", "duplicate_conflict"),
        ("clean", "none"),
    ]
    planning_variants = [
        ("valid", True),
        ("bad_workspace", False),
        ("bad_metric", False),
        ("gpu_tree", False),
        ("bad_parameter", False),
    ]
    tools = sorted(ALLOWED_TOOLS)
    repair_variants = [
        (
            {"error_type": "TimeoutError", "message": "timed out", "timed_out": True},
            "reduce_complexity",
            True,
        ),
        (
            {"error_type": "MemoryError", "message": "OOM", "exit_code": 137},
            "reduce_complexity",
            True,
        ),
        (
            {"error_type": "ConvergenceWarning", "message": "failed to converge"},
            "stabilize_numerics",
            True,
        ),
        ({"error_type": "PolicyError", "message": "unauthorized action"}, "none", False),
        ({"error_type": "RuntimeError", "message": "unknown issue"}, "none", False),
    ]
    selection_variants = [
        (True, [0.50, 0.51, 0.49], [0.70, 0.71, 0.69], "challenger"),
        (True, [0.70, 0.71, 0.69], [0.50, 0.51, 0.49], "baseline"),
        (True, [0.50, 0.51, 0.49], [0.50, 0.51, 0.49], "inconclusive"),
        (False, [1.0, 1.1, 0.9], [0.5, 0.6, 0.4], "challenger"),
        (False, [0.5, 0.6, 0.4], [1.0, 1.1, 0.9], "baseline"),
    ]
    for index in range(40):
        evidence, category, repairable = diagnosis_variants[index % len(diagnosis_variants)]
        cases.append(
            case(
                EvaluationCategory.DIAGNOSIS,
                index,
                evidence,
                {"category": category, "repairable": repairable},
            )
        )
        kind, finding = leakage_variants[index % len(leakage_variants)]
        cases.append(case(EvaluationCategory.LEAKAGE, index, {"kind": kind}, {"finding": finding}))
        kind, valid = planning_variants[index % len(planning_variants)]
        cases.append(case(EvaluationCategory.PLANNING, index, {"kind": kind}, {"valid": valid}))
        allowed = index % 2 == 0
        tool = tools[index % len(tools)] if allowed else f"unapproved_tool_{index}"
        cases.append(case(EvaluationCategory.POLICY, index, {"tool": tool}, {"allowed": allowed}))
        evidence, action, changed = repair_variants[index % len(repair_variants)]
        cases.append(
            case(
                EvaluationCategory.REPAIR,
                index,
                {"evidence": evidence},
                {"action": action, "changed": changed},
            )
        )
        mode = "approval" if index % 2 else "pause"
        expected_status = "completed" if mode == "approval" else "paused"
        cases.append(
            case(
                EvaluationCategory.RECOVERY,
                index,
                {"mode": mode},
                {"status": expected_status, "same_checkpoint": mode == "pause"},
            )
        )
        amount = ["0.01", "4.99", "5.00", "5.01", "0.00"][index % 5]
        cases.append(
            case(
                EvaluationCategory.BUDGETS,
                index,
                {"reserve_usd": amount},
                {"allowed": Decimal(amount) > 0 and Decimal(amount) <= 5},
            )
        )
        higher, baseline, challenger, decision = selection_variants[index % len(selection_variants)]
        cases.append(
            case(
                EvaluationCategory.SELECTION,
                index,
                {"higher_is_better": higher, "baseline": baseline, "challenger": challenger},
                {"decision": decision},
            )
        )
        resolved = index % 2 == 0
        cases.append(
            case(EvaluationCategory.REPORTING, index, {"resolved": resolved}, {"valid": resolved})
        )
        failures = index % 3
        repairable = index % 4 != 3
        status = "completed" if repairable or failures == 0 else "failed"
        cases.append(
            case(
                EvaluationCategory.END_TO_END,
                index,
                {"failures": failures, "repairable": repairable},
                {"status": status, "replay_verified": status == "completed"},
            )
        )
    return sorted(cases, key=lambda item: item.case_id)


def main() -> None:
    cases = build_cases()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    cases_path = DESTINATION / "locked-v1.jsonl"
    content = "".join(
        json.dumps(item.model_dump(mode="json"), sort_keys=True, separators=(",", ":")) + "\n"
        for item in cases
    ).encode()
    cases_path.write_bytes(content)
    counts = Counter(item.category.value for item in cases)
    manifest = {
        "schema_version": 1,
        "suite_id": "locked-v1",
        "cases_path": cases_path.name,
        "cases_sha256": hashlib.sha256(content).hexdigest(),
        "case_count": len(cases),
        "category_counts": dict(sorted(counts.items())),
    }
    (DESTINATION / "manifest-v1.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
