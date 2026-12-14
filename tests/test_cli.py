import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from experimentforge.cli import app
from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import TaskType
from experimentforge.execution.sandbox import IsolatedExperimentEngine, WorkerOutcome


def test_validate_config_uses_offline_defaults() -> None:
    result = CliRunner().invoke(app, ["validate-config"])
    assert result.exit_code == 0
    assert '"provider": "ollama"' in result.stdout
    assert '"hosted_enabled": false' in result.stdout


def test_operational_agent_cli_rejects_unknown_reasoning_provider() -> None:
    result = CliRunner().invoke(
        app,
        [
            "agent-start",
            "361235",
            "Improve validation performance with bounded experiments.",
            "--operational",
            "--reasoning-provider",
            "remote-unknown",
        ],
    )
    assert result.exit_code != 0
    assert "reasoning provider must be 'ollama' or 'mock'" in result.output


def test_checkpointed_agent_cli_start_status_and_approval_resume(tmp_path: Path) -> None:
    database = tmp_path / "campaigns.db"
    runner = CliRunner()
    started = runner.invoke(
        app,
        [
            "agent-start",
            "361235",
            "Improve validation performance with bounded experiments.",
            "--database",
            str(database),
            "--exceptional-action",
        ],
    )
    assert started.exit_code == 0, started.output
    paused = json.loads(started.stdout)
    assert paused["status"] == "paused"
    campaign_id = paused["campaign_id"]
    status = runner.invoke(app, ["agent-status", campaign_id, "--database", str(database)])
    assert status.exit_code == 0, status.output
    assert json.loads(status.stdout)["phase"] == "awaiting_approval"
    resumed = runner.invoke(
        app,
        [
            "agent-resume",
            campaign_id,
            "--approve",
            "--approved-by",
            "cli-reviewer@example.test",
            "--database",
            str(database),
        ],
    )
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.stdout)["status"] == "completed"


def test_export_report_command_verifies_and_writes_bundle(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    artifact = evidence / "result.json"
    artifact.write_text('{"score":0.9}\n')
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    specification = tmp_path / "report.json"
    specification.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "title": "Verified model card",
                "task_id": 7,
                "report_kind": "model_card",
                "citations": [
                    {
                        "citation_id": "E001",
                        "path": "result.json",
                        "sha256": digest,
                        "description": "Measured locked result",
                    }
                ],
                "claims": [
                    {
                        "claim_id": "C001",
                        "text": "The measured score is recorded in the cited result.",
                        "citation_ids": ["E001"],
                    }
                ],
                "sections": [{"heading": "Evaluation", "claim_ids": ["C001"]}],
                "limitations": ["This fixture covers one pinned task."],
            }
        )
    )
    destination = tmp_path / "export"
    result = CliRunner().invoke(
        app,
        ["export-report", str(specification), str(evidence), str(destination)],
    )
    assert result.exit_code == 0, result.output
    assert (destination / "report.md").is_file()


def cli_fixture(tmp_path: Path) -> tuple[Path, Path]:
    entry = ManifestEntry(
        suite="OpenML-CC18",
        suite_id=99,
        task_id=7,
        task_type=TaskType.BINARY,
        dataset_id=17,
        dataset_name="tiny",
        dataset_version=1,
        target="class",
        license="Public",
        source_url="https://openml.org/data/17",
        source_sha256="a" * 64,
        split_url="https://openml.org/split/7",
        split_sha256="b" * 64,
        rows=6,
        features=3,
        cached_total_columns=3,
        schema_sha256="c" * 64,
        missing_percent=0,
        symbolic_features=2,
        classes=2,
        selection_rank=1,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(DatasetManifest(entries=(entry,)).model_dump(mode="json")), encoding="utf-8"
    )
    cache = tmp_path / "cache"
    task_root = cache / "OpenML-CC18" / "7"
    task_root.mkdir(parents=True)
    (task_root / "dataset.arff").write_text(
        "@relation tiny\n@attribute x numeric\n@attribute kind {a,b}\n"
        "@attribute class {no,yes}\n@data\n"
        "0,a,no\n1,b,yes\n2,a,no\n3,b,yes\n4,a,no\n5,b,yes\n",
        encoding="utf-8",
    )
    (task_root / "splits.arff").write_text(
        "@relation splits\n@attribute type {TRAIN,TEST}\n@attribute rowid numeric\n"
        "@attribute repeat numeric\n@attribute fold numeric\n@data\n"
        "TRAIN,0,0,0\nTRAIN,1,0,0\nTRAIN,2,0,0\nTRAIN,3,0,0\n"
        "TEST,4,0,0\nTEST,5,0,0\n",
        encoding="utf-8",
    )
    return manifest_path, cache


def test_profile_and_baseline_commands_write_artifacts(tmp_path: Path) -> None:
    manifest, cache = cli_fixture(tmp_path)
    profile_output = tmp_path / "profile.json"
    profile = CliRunner().invoke(
        app,
        [
            "profile-task",
            "7",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--output",
            str(profile_output),
        ],
    )
    assert profile.exit_code == 0, profile.output
    assert json.loads(profile_output.read_text())["profile"]["rows"] == 6

    baseline_output = tmp_path / "baseline.json"
    baseline = CliRunner().invoke(
        app,
        [
            "run-baseline",
            "7",
            "--family",
            "linear",
            "--max-splits",
            "1",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--output",
            str(baseline_output),
        ],
    )
    assert baseline.exit_code == 0, baseline.output
    assert json.loads(baseline_output.read_text())["metric"] == "roc_auc"


def test_baseline_command_rejects_unknown_family(tmp_path: Path) -> None:
    manifest, cache = cli_fixture(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "run-baseline",
            "7",
            "--family",
            "mystery",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
        ],
    )
    assert result.exit_code != 0
    assert "dummy or linear" in result.output


def test_execute_experiment_command_compiles_typed_specification(tmp_path: Path) -> None:
    manifest, cache = cli_fixture(tmp_path)
    workspace_root = tmp_path / "workspaces"
    result = CliRunner().invoke(
        app,
        [
            "execute-experiment",
            "7",
            "random_forest",
            "campaign/run-1",
            "--parameters",
            '{"n_estimators": 10}',
            "--max-splits",
            "1",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--workspace-root",
            str(workspace_root),
            "--mlflow-database",
            str(tmp_path / "mlflow.db"),
            "--mlflow-artifacts",
            str(tmp_path / "mlflow-artifacts"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"status": "completed"' in result.output
    assert '"tracking_run_id":' in result.output
    assert (workspace_root / "campaign" / "run-1" / "run.json").is_file()


def test_execute_isolated_command_dispatches_typed_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, cache = cli_fixture(tmp_path)
    outcome = WorkerOutcome(
        container_name="experimentforge-test",
        exit_code=0,
        timed_out=False,
        stdout="completed",
        stderr="",
    )
    monkeypatch.setattr(
        "experimentforge.cli.DockerWorkerRunner.run", lambda *_args, **_kwargs: outcome
    )
    output = tmp_path / "isolated"
    result = CliRunner().invoke(
        app,
        [
            "execute-isolated",
            "7",
            "linear",
            "campaign/run-1",
            str(output),
            "--max-splits",
            "1",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--control-root",
            str(tmp_path / "control"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"timed_out": false' in result.output


def test_optimize_command_runs_bounded_study(tmp_path: Path) -> None:
    manifest, cache = cli_fixture(tmp_path)
    workspace_root = tmp_path / "workspaces"
    result = CliRunner().invoke(
        app,
        [
            "optimize-task",
            "7",
            "linear",
            "study",
            "--trials",
            "1",
            "--timeout-seconds",
            "30",
            "--max-splits",
            "1",
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--workspace-root",
            str(workspace_root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"completed_trials": 1' in result.output
    assert (workspace_root / "study" / "study.json").is_file()


def test_locked_benchmark_forces_isolated_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, cache = cli_fixture(tmp_path)
    observed: list[object] = []
    summary = Mock()
    summary.failures = ()
    summary.model_dump_json.return_value = "{}"

    def run(runner: object) -> object:
        observed.append(runner.engine)  # type: ignore[attr-defined]
        return summary

    monkeypatch.setattr("experimentforge.cli.BenchmarkRunner.run", run)
    monkeypatch.setattr(
        "experimentforge.cli.validate_benchmark_freeze", lambda *_args, **_kwargs: None
    )
    result = CliRunner().invoke(
        app,
        [
            "benchmark-run",
            "locked",
            "--output-root",
            str(tmp_path / "benchmarks"),
            "--manifest-path",
            str(manifest),
            "--cache",
            str(cache),
            "--control-root",
            str(tmp_path / "control"),
            "--worker-image",
            "sha256:" + "b" * 64,
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(observed) == 1
    assert isinstance(observed[0], IsolatedExperimentEngine)


def test_compare_runs_command_writes_statistical_evidence(tmp_path: Path) -> None:
    baseline = {
        "task_id": 1,
        "model_family": "linear",
        "metric": "roc_auc",
        "higher_is_better": True,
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
            for index, score in enumerate((0.5, 0.51, 0.49))
        ],
        "mean_score": 0.5,
        "std_score": 0.01,
    }
    challenger = {**baseline, "model_family": "extra_trees"}
    challenger["fold_results"] = [
        {**fold, "score": fold["score"] + 0.1} for fold in baseline["fold_results"]
    ]
    challenger["mean_score"] = 0.6
    baseline_path = tmp_path / "baseline.json"
    challenger_path = tmp_path / "challenger.json"
    output = tmp_path / "comparison.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    challenger_path.write_text(json.dumps(challenger), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "compare-runs",
            str(baseline_path),
            str(challenger_path),
            str(output),
            "--bootstrap-samples",
            "500",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["decision"] == "challenger"


def test_evaluate_locked_command_writes_case_level_evidence(tmp_path: Path) -> None:
    output = tmp_path / "locked-summary.json"
    result = CliRunner().invoke(
        app,
        [
            "evaluate-locked",
            "--manifest",
            "data/evaluation/manifest-v1.json",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["total"] == 400
    assert persisted["passed"] == 400
    assert len(persisted["results"]) == 400


def test_evaluate_repair_ablation_command_writes_paired_evidence(tmp_path: Path) -> None:
    output = tmp_path / "repair-ablation.json"
    result = CliRunner().invoke(
        app,
        [
            "evaluate-repair-ablation",
            "--manifest",
            "data/evaluation/manifest-v1.json",
            "--output",
            str(output),
            "--bootstrap-samples",
            "2000",
        ],
    )
    assert result.exit_code == 0, result.output
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["beats_planner_only"] is True
    assert persisted["absolute_success_lift"] == 0.5
    assert len(persisted["cases"]) == 40


def test_evaluate_contract_gates_command_preserves_scope(tmp_path: Path) -> None:
    output = tmp_path / "contract-gates.json"
    result = CliRunner().invoke(
        app,
        [
            "evaluate-contract-gates",
            "--manifest",
            "data/evaluation/manifest-v1.json",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["covered_gates_pass"] is True
    assert len(persisted["excluded_release_gates"]) == 3
