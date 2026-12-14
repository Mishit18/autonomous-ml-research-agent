"""ExperimentForge command line interface."""

import json
from dataclasses import asdict
from pathlib import Path

import typer

from experimentforge.config import Settings
from experimentforge.data.loader import load_task
from experimentforge.data.openml import (
    Candidate,
    DatasetManifest,
    ManifestEntry,
    enrich_manifest_schema,
    feasible_candidates,
    load_candidate,
    load_suite_candidates,
    materialize_manifest,
    select_diverse,
    suite_task_ids,
    validate_locked_manifest,
    verify_cached_manifest,
    write_manifest,
)
from experimentforge.domain.models import DatasetRef, ExperimentSpec, TaskType
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.research.baselines import run_baseline
from experimentforge.research.profiling import detect_split_overlap, profile_data

app = typer.Typer(no_args_is_help=True)


def _read_manifest(path: Path) -> DatasetManifest:
    return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _manifest_entry(manifest: DatasetManifest, task_id: int) -> ManifestEntry:
    matches = [entry for entry in manifest.entries if entry.task_id == task_id]
    if len(matches) != 1:
        raise typer.BadParameter(f"task ID {task_id} does not identify exactly one manifest entry")
    return matches[0]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@app.callback()
def main() -> None:
    """Operate the ExperimentForge research system."""


@app.command("validate-config")
def validate_config() -> None:
    """Validate configuration without exposing secrets."""
    settings = Settings()
    typer.echo(
        json.dumps(
            {
                "environment": settings.env,
                "provider": settings.provider,
                "hosted_enabled": settings.hosted_enabled,
                "hosted_budget_usd": settings.hosted_lifetime_budget_usd,
                "workspace_root": str(settings.workspace_root),
            },
            indent=2,
        )
    )


@app.command("build-manifest")
def build_manifest(
    output: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    tasks_per_suite: int = typer.Option(12, min=1),
) -> None:
    """Select, acquire, hash, and pin the public benchmark tasks."""
    suites = (
        ("OpenML-CC18", 99, TaskType.BINARY),
        ("OpenML-CTR23", 353, TaskType.REGRESSION),
    )
    selected: list[Candidate] = []
    for name, suite_id, default_type in suites:
        typer.echo(f"Discovering {name}...")
        candidates = load_suite_candidates(
            name, suite_id, default_type, suite_task_ids(suite_id), load_candidate
        )
        feasible = feasible_candidates(candidates)
        typer.echo(f"Eligible under compute ceiling: {len(feasible)}/{len(candidates)}")
        selected.extend(select_diverse(feasible, tasks_per_suite))
    typer.echo(f"Downloading and hashing {len(selected)} tasks...")
    manifest = materialize_manifest(selected, cache)
    write_manifest(manifest, output)
    typer.echo(f"Wrote {output} with {len(manifest.entries)} pinned tasks")


@app.command("validate-manifest")
def validate_manifest(path: Path = Path("data/manifests/benchmark-v1.json")) -> None:
    """Validate a committed benchmark manifest against its schema."""
    manifest = _read_manifest(path)
    validate_locked_manifest(manifest)
    typer.echo(f"Valid manifest: {len(manifest.entries)} tasks")


@app.command("verify-cache")
def verify_cache(
    path: Path = Path("data/manifests/benchmark-v1.json"), cache: Path = Path("data/cache")
) -> None:
    """Recompute all cached dataset and split digests from the locked manifest."""
    manifest = _read_manifest(path)
    validate_locked_manifest(manifest)
    verify_cached_manifest(manifest, cache)
    typer.echo(f"Verified cache for {len(manifest.entries)} tasks")


@app.command("pin-cached-schemas")
def pin_cached_schemas(
    path: Path = Path("data/manifests/benchmark-v1.json"), cache: Path = Path("data/cache")
) -> None:
    """Derive and pin ARFF schema evidence without contacting OpenML."""
    manifest = enrich_manifest_schema(_read_manifest(path), cache)
    write_manifest(manifest, path)
    validate_locked_manifest(manifest)
    typer.echo(f"Pinned cached schemas for {len(manifest.entries)} tasks")


@app.command("profile-task")
def profile_task(
    task_id: int,
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    output: Path | None = None,
) -> None:
    """Profile one pinned task and emit evidence-backed leakage findings."""
    manifest = _read_manifest(manifest_path)
    loaded = load_task(_manifest_entry(manifest, task_id), cache)
    profile = profile_data(loaded.features, loaded.target, loaded.entry.task_type)
    overlaps = [
        finding.model_dump(mode="json")
        for split in loaded.splits
        if (
            finding := detect_split_overlap(
                loaded.features, split.train_indices, split.test_indices
            )
        )
        is not None
    ]
    destination = output or Path(f"artifacts/profiles/task-{task_id}.json")
    _write_json(
        destination,
        {
            "task_id": task_id,
            "profile": profile.model_dump(mode="json"),
            "split_overlap_findings": overlaps,
        },
    )
    typer.echo(f"Wrote profile to {destination}")


@app.command("run-baseline")
def baseline_task(
    task_id: int,
    family: str = typer.Option("dummy", help="dummy or linear"),
    max_splits: int | None = typer.Option(None, min=1),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    output: Path | None = None,
) -> None:
    """Run a deterministic baseline on official OpenML partitions."""
    if family not in {"dummy", "linear"}:
        raise typer.BadParameter("family must be dummy or linear")
    manifest = _read_manifest(manifest_path)
    loaded = load_task(_manifest_entry(manifest, task_id), cache)
    result = run_baseline(loaded, family, max_splits=max_splits)  # type: ignore[arg-type]
    destination = output or Path(f"artifacts/baselines/task-{task_id}-{family}.json")
    _write_json(destination, asdict(result))
    typer.echo(f"Wrote baseline result to {destination}")


@app.command("execute-experiment")
def execute_experiment(
    task_id: int,
    family: str,
    workspace: str,
    parameters: str = typer.Option("{}", help="JSON object of bounded model parameters"),
    max_splits: int | None = typer.Option(None, min=1),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    workspace_root: Path = Path("artifacts/workspaces"),
) -> None:
    """Compile and execute one allowlisted experiment specification."""
    decoded_parameters = json.loads(parameters)
    if not isinstance(decoded_parameters, dict):
        raise typer.BadParameter("parameters must decode to a JSON object")
    manifest = _read_manifest(manifest_path)
    entry = _manifest_entry(manifest, task_id)
    loaded = load_task(entry, cache)
    primary_metric = {
        TaskType.BINARY: "roc_auc",
        TaskType.MULTICLASS: "log_loss",
        TaskType.REGRESSION: "rmse",
    }[entry.task_type]
    spec = ExperimentSpec(
        dataset=DatasetRef(
            suite=entry.suite,  # type: ignore[arg-type]
            task_id=entry.task_id,
            dataset_id=entry.dataset_id,
            dataset_version=entry.dataset_version,
            target=entry.target,
            task_type=entry.task_type,
            sha256=entry.source_sha256,
        ),
        primary_metric=primary_metric,  # type: ignore[arg-type]
        model_family=family,  # type: ignore[arg-type]
        model_parameters=decoded_parameters,
        workspace=workspace,
    )
    record = ExperimentEngine(workspace_root).execute(spec, loaded, max_splits=max_splits)
    typer.echo(record.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
