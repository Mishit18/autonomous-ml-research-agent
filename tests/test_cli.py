import json
from pathlib import Path

from typer.testing import CliRunner

from experimentforge.cli import app
from experimentforge.data.openml import DatasetManifest, ManifestEntry
from experimentforge.domain.models import TaskType


def test_validate_config_uses_offline_defaults() -> None:
    result = CliRunner().invoke(app, ["validate-config"])
    assert result.exit_code == 0
    assert '"provider": "mock"' in result.stdout
    assert '"hosted_enabled": false' in result.stdout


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
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"status": "completed"' in result.output
    assert (workspace_root / "campaign" / "run-1" / "run.json").is_file()
