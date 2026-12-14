"""ExperimentForge command line interface."""

import json
from pathlib import Path

import typer

from experimentforge.config import Settings
from experimentforge.data.openml import (
    Candidate,
    DatasetManifest,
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
from experimentforge.domain.models import TaskType

app = typer.Typer(no_args_is_help=True)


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
    manifest = DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    validate_locked_manifest(manifest)
    typer.echo(f"Valid manifest: {len(manifest.entries)} tasks")


@app.command("verify-cache")
def verify_cache(
    path: Path = Path("data/manifests/benchmark-v1.json"), cache: Path = Path("data/cache")
) -> None:
    """Recompute all cached dataset and split digests from the locked manifest."""
    manifest = DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    validate_locked_manifest(manifest)
    verify_cached_manifest(manifest, cache)
    typer.echo(f"Verified cache for {len(manifest.entries)} tasks")


if __name__ == "__main__":
    app()
