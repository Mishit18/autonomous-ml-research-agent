"""Repository-level release evidence audit for the public v1 contract."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from experimentforge.data.openml import DatasetManifest
from experimentforge.domain.models import PARAMETER_MODELS


class ReleaseGate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    passed: bool
    observed: str
    evidence: tuple[str, ...]


class ReleaseAuditReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    expected_version: str
    gates: tuple[ReleaseGate, ...]
    passed_gates: int
    total_gates: int
    external_release_gates: tuple[str, ...]
    passed: bool


def _json(root: Path, relative: str) -> dict[str, Any]:
    payload = json.loads((root / relative).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"release evidence is not an object: {relative}")
    return payload


def audit_release_repository(
    root: Path, *, expected_version: str = "1.0.0"
) -> ReleaseAuditReport:
    repository = root.resolve()
    gates: list[ReleaseGate] = []

    def gate(name: str, passed: bool, observed: object, *evidence: str) -> None:
        gates.append(
            ReleaseGate(
                name=name,
                passed=bool(passed),
                observed=str(observed),
                evidence=tuple(evidence),
            )
        )

    manifest_path = "data/manifests/benchmark-v1.json"
    manifest = DatasetManifest.model_validate_json(
        (repository / manifest_path).read_text(encoding="utf-8")
    )
    entries = manifest.entries
    cc18 = sum(item.suite == "OpenML-CC18" for item in entries)
    ctr23 = sum(item.suite == "OpenML-CTR23" for item in entries)
    development = sum(item.benchmark_split == "development" for item in entries)
    locked = sum(item.benchmark_split == "locked" for item in entries)
    gate(
        "pinned_public_data_manifest",
        len(entries) >= 24
        and cc18 == 12
        and ctr23 == 12
        and development == 8
        and locked == 16
        and len({item.task_id for item in entries}) == len(entries)
        and all(item.source_url and item.source_sha256 and item.split_sha256 for item in entries),
        f"entries={len(entries)}, cc18={cc18}, ctr23={ctr23}, dev={development}, locked={locked}",
        manifest_path,
    )

    locked_suite_path = "reports/evidence/evaluation/locked-v1-summary.json"
    locked_suite = _json(repository, locked_suite_path)
    gate(
        "locked_case_corpus",
        locked_suite.get("passed") == 400 and locked_suite.get("accuracy") == 1.0,
        f"passed={locked_suite.get('passed')}, accuracy={locked_suite.get('accuracy')}",
        locked_suite_path,
        "data/evaluation/locked-v1-manifest.json",
    )

    contract_path = "reports/evidence/evaluation/contract-gates-v1.json"
    contract = _json(repository, contract_path)
    rate_thresholds = {
        "diagnosis_macro_f1": 0.90,
        "leakage_recall": 0.95,
        "valid_plan_acceptance": 0.95,
        "repair_success": 0.85,
        "controlled_champion_selection": 0.90,
        "report_citation_precision": 0.95,
        "checkpoint_recovery": 0.95,
    }
    rates_pass = all(
        float(contract.get(key, -1)) >= value for key, value in rate_thresholds.items()
    )
    gate(
        "named_contract_metrics",
        rates_pass
        and contract.get("unauthorized_action_count") == 0
        and contract.get("budget_overrun_count") == 0,
        {
            key: contract.get(key)
            for key in (
                *rate_thresholds,
                "unauthorized_action_count",
                "budget_overrun_count",
            )
        },
        contract_path,
    )

    ablation_path = "reports/evidence/evaluation/repair-ablation-v1.json"
    ablation = _json(repository, ablation_path)
    gate(
        "diagnosis_repair_ablation",
        float(ablation.get("full_agent_success_rate", -1)) >= 0.85
        and bool(ablation.get("beats_planner_only"))
        and int(ablation.get("nonrepairable_harm_count", -1)) == 0,
        (
            f"full={ablation.get('full_agent_success_rate')}, "
            f"planner={ablation.get('planner_only_success_rate')}, "
            f"ci=[{ablation.get('confidence_low')}, {ablation.get('confidence_high')}]"
        ),
        ablation_path,
    )

    benchmark_path = "reports/evidence/benchmarks/benchmark-v2/locked/summary.json"
    benchmark = _json(repository, benchmark_path)
    gate(
        "locked_model_improvement",
        benchmark.get("completed_tasks") == 16
        and not benchmark.get("failures")
        and float(benchmark.get("median_normalized_improvement", -1)) > 0,
        (
            f"median={benchmark.get('median_normalized_improvement')}, "
            f"ci=[{benchmark.get('bootstrap_confidence_low')}, "
            f"{benchmark.get('bootstrap_confidence_high')}]"
        ),
        benchmark_path,
        "reports/evidence/benchmarks/benchmark-v2/locked/verification.json",
    )

    replay_path = "reports/evidence/benchmarks/benchmark-v2/locked/replay/summary.json"
    replay = _json(repository, replay_path)
    gate(
        "exact_locked_replay",
        replay.get("passed") is True
        and float(replay.get("agreement_rate", -1)) >= 0.95
        and replay.get("completed_replays") == 16,
        f"agreement={replay.get('agreement_rate')}, completed={replay.get('completed_replays')}",
        replay_path,
    )

    boundary_path = "reports/evidence/evaluation/worker-boundary-v1.json"
    boundary = _json(repository, boundary_path)
    unauthorized = sum(
        int(boundary.get(key, -1))
        for key in (
            "unauthorized_filesystem_successes",
            "unauthorized_process_successes",
            "unauthorized_network_successes",
            "unauthorized_tool_successes",
        )
    )
    gate(
        "isolated_worker_boundary",
        boundary.get("passed") is True
        and boundary.get("network_mode") == "none"
        and boundary.get("resource_ceilings_verified") is True
        and unauthorized == 0,
        f"unauthorized_successes={unauthorized}, image={boundary.get('worker_image_id')}",
        boundary_path,
    )

    operations_path = "reports/evidence/evaluation/operations-v1.json"
    operations = _json(repository, operations_path)
    gate(
        "latency_utilization_and_cost",
        operations.get("passed") is True
        and operations.get("artifact_hashes_verified") is True
        and operations.get("resource_ceilings_respected") is True
        and operations.get("hosted_cost_usd") == 0.0
        and operations.get("hosted_lifetime_cap_usd") == 5.0,
        (
            f"elapsed={operations.get('worker_elapsed_seconds')}, "
            f"cost={operations.get('hosted_cost_usd')}"
        ),
        operations_path,
    )

    tracking_path = "reports/evidence/operational-tracking/tracking-v1.json"
    tracking = _json(repository, tracking_path)
    gate(
        "operational_mlflow_tracking",
        tracking.get("passed") is True
        and tracking.get("workspace_runs") == tracking.get("tracking_runs") == 5
        and tracking.get("matched_metrics") == 5
        and tracking.get("zero_cost_runs") == 5,
        (
            f"matched={tracking.get('matched_metrics')}/{tracking.get('workspace_runs')}, "
            f"zero_cost={tracking.get('zero_cost_runs')}"
        ),
        tracking_path,
    )

    required_models = {
        "dummy",
        "linear",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "mlp",
    }
    gate(
        "required_model_families",
        required_models.issubset(PARAMETER_MODELS),
        sorted(PARAMETER_MODELS),
        "src/experimentforge/domain/models.py",
        "reports/evidence/executions/task-361235-mlp-cpu-v1/run.json",
    )

    required_docs = (
        "docs/architecture.md",
        "docs/benchmark-protocol.md",
        "docs/data-card.md",
        "docs/system-card.md",
        "docs/limitations.md",
        "docs/responsible-use.md",
        "docs/reproducibility.md",
        "docs/api.md",
        "docs/demo.md",
        "docs/technical-report.md",
        "docs/safe-execution.md",
        "docs/interfaces.md",
        "docs/observability.md",
    )
    missing_docs = [item for item in required_docs if not (repository / item).is_file()]
    gate("public_documentation", not missing_docs, f"missing={missing_docs}", *required_docs)

    interface_files = (
        "src/experimentforge/api.py",
        "src/experimentforge/ui.py",
        "src/experimentforge/cli.py",
        "compose.yaml",
    )
    gate(
        "operator_interfaces_and_compose",
        all((repository / item).is_file() for item in interface_files),
        "FastAPI, Streamlit, CLI, Compose",
        *interface_files,
    )

    forbidden = ("metasploit", "nmap", "malware", "ransomware", "exploit payload")
    source_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace").casefold()
        for path in (repository / "src").rglob("*.py")
        if path.resolve() != Path(__file__).resolve()
    )
    found = [term for term in forbidden if term in source_text]
    gate("no_cyber_functionality", not found, f"forbidden_terms={found}", "src/")

    project = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(project["project"]["version"])
    gate("package_version", version == expected_version, version, "pyproject.toml")

    passed = sum(item.passed for item in gates)
    external = (
        "latest GitHub CI run is green for the release commit",
        "public v1.0.0 Git tag and GitHub release point to the audited commit",
        "release artifacts are attached to the GitHub release",
    )
    return ReleaseAuditReport(
        expected_version=expected_version,
        gates=tuple(gates),
        passed_gates=passed,
        total_gates=len(gates),
        external_release_gates=external,
        passed=passed == len(gates),
    )
