"""ExperimentForge command line interface."""

import json
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

import typer

from experimentforge.agent.graph import CampaignGraph
from experimentforge.agent.runtime import ResearchRuntime
from experimentforge.agent.state import CampaignState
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
from experimentforge.domain.models import (
    DatasetRef,
    ExperimentResources,
    ExperimentSpec,
    TaskType,
)
from experimentforge.evaluation.boundary import evaluate_worker_boundary
from experimentforge.evaluation.operations import build_operational_metrics_report
from experimentforge.evaluation.suite import (
    evaluate_contract_gates,
    evaluate_repair_ablation,
    evaluate_suite,
)
from experimentforge.evaluation.tracking import evaluate_operational_tracking
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import (
    DockerWorkerPolicy,
    DockerWorkerRunner,
    IsolatedExperimentEngine,
    WorkerRequest,
)
from experimentforge.optimization.study import OptunaStudyRunner, StudyBudget
from experimentforge.providers.base import ReasoningProvider
from experimentforge.providers.mock import MockProvider
from experimentforge.providers.ollama import OllamaProvider
from experimentforge.reporting.evidence import EvidenceReport, EvidenceStore, write_report_bundle
from experimentforge.research.baselines import run_baseline
from experimentforge.research.benchmark import (
    BenchmarkProtocol,
    BenchmarkRunner,
    replay_benchmark_champions,
    validate_benchmark_freeze,
    verify_benchmark_evidence,
)
from experimentforge.research.comparison import compare_results, result_from_mapping
from experimentforge.research.profiling import detect_split_overlap, profile_data
from experimentforge.tracking.mlflow import MLflowTracker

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


def _primary_metric(task_type: TaskType) -> str:
    return {
        TaskType.BINARY: "roc_auc",
        TaskType.MULTICLASS: "log_loss",
        TaskType.REGRESSION: "rmse",
    }[task_type]


def _tracker(database: Path | None, artifacts: Path) -> MLflowTracker | None:
    if database is None:
        return None
    database.parent.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    database_uri = f"sqlite:///{database.resolve().as_posix()}"
    return MLflowTracker(database_uri, artifact_root_uri=artifacts.resolve().as_uri())


def _operational_runtime(
    *,
    manifest_path: Path,
    cache: Path,
    artifact_root: Path,
    control_root: Path,
    worker_image: str,
    reasoning_provider: str,
    mlflow_database: Path,
    mlflow_artifacts: Path,
) -> ResearchRuntime:
    provider: ReasoningProvider
    if reasoning_provider == "ollama":
        provider = OllamaProvider()
    elif reasoning_provider == "mock":
        provider = MockProvider(
            {
                "*": {
                    "hypotheses": [
                        {
                            "hypothesis_id": "H01",
                            "category": "model_class",
                            "statement": (
                                "Bounded gradient boosting may capture stable nonlinear "
                                "interactions."
                            ),
                            "rationale": (
                                "The measured profile and linear baseline justify testing a "
                                "nonlinear learner on identical fixed folds."
                            ),
                            "expected_direction": "improve",
                            "evidence_refs": ["profile:feature-types", "baseline:linear"],
                            "priority": 5,
                        },
                        {
                            "hypothesis_id": "H02",
                            "category": "model_class",
                            "statement": (
                                "A randomized tree ensemble provides a distinct nonlinear "
                                "comparison."
                            ),
                            "rationale": (
                                "The measured profile supports a bounded ensemble comparison "
                                "without changing data, folds, or resource policy."
                            ),
                            "expected_direction": "inconclusive",
                            "evidence_refs": ["profile:rows-features", "baseline:dummy"],
                            "priority": 4,
                        },
                    ]
                }
            }
        )
    else:
        raise typer.BadParameter("reasoning provider must be 'ollama' or 'mock'")
    return ResearchRuntime(
        manifest=_read_manifest(manifest_path),
        cache_root=cache,
        artifact_root=artifact_root,
        engine=IsolatedExperimentEngine(
            artifact_root / "workspaces",
            runner=DockerWorkerRunner(DockerWorkerPolicy(image=worker_image)),
            manifest_file=manifest_path,
            cache_root=cache,
            control_root=control_root,
            tracker=_tracker(mlflow_database, mlflow_artifacts),
        ),
        reasoning_provider=provider,
        reasoning_provider_name=reasoning_provider,
    )


@app.command("agent-start")
def agent_start(
    task_id: int,
    objective: str,
    database: Path = Path("artifacts/control/campaigns.db"),
    exceptional_action: bool = False,
    operational: bool = False,
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    artifact_root: Path = Path("artifacts"),
    control_root: Path = Path("artifacts/agent-worker-control"),
    worker_image: str = "experimentforge-worker:dev",
    reasoning_provider: str = "ollama",
    mlflow_database: Path = Path("artifacts/control/mlflow.db"),
    mlflow_artifacts: Path = Path("artifacts/mlflow"),
) -> None:
    """Start a checkpointed bounded research workflow."""
    initial = CampaignState(
        task_id=task_id,
        objective=objective,
        exceptional_action=exceptional_action,
        execution_mode="operational" if operational else "semantic",
    )
    runtime = (
        _operational_runtime(
            manifest_path=manifest_path,
            cache=cache,
            artifact_root=artifact_root,
            control_root=control_root,
            worker_image=worker_image,
            reasoning_provider=reasoning_provider,
            mlflow_database=mlflow_database,
            mlflow_artifacts=mlflow_artifacts,
        )
        if operational
        else None
    )
    with CampaignGraph(database, runtime=runtime) as graph:
        result = graph.start(initial)
    typer.echo(result.model_dump_json(indent=2))


@app.command("agent-status")
def agent_status(
    campaign_id: UUID,
    database: Path = Path("artifacts/control/campaigns.db"),
    output: Path | None = None,
) -> None:
    """Read a campaign from its durable checkpoint."""
    with CampaignGraph(database) as graph:
        result = graph.snapshot(campaign_id)
    if output is not None:
        _write_json(output, result.model_dump(mode="json"))
    typer.echo(result.model_dump_json(indent=2))


@app.command("agent-resume")
def agent_resume(
    campaign_id: UUID,
    approve: bool = False,
    approved_by: str | None = None,
    database: Path = Path("artifacts/control/campaigns.db"),
    operational: bool = False,
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    artifact_root: Path = Path("artifacts"),
    control_root: Path = Path("artifacts/agent-worker-control"),
    worker_image: str = "experimentforge-worker:dev",
    reasoning_provider: str = "ollama",
    mlflow_database: Path = Path("artifacts/control/mlflow.db"),
    mlflow_artifacts: Path = Path("artifacts/mlflow"),
) -> None:
    """Resume a paused campaign, optionally recording independent approval."""
    runtime = (
        _operational_runtime(
            manifest_path=manifest_path,
            cache=cache,
            artifact_root=artifact_root,
            control_root=control_root,
            worker_image=worker_image,
            reasoning_provider=reasoning_provider,
            mlflow_database=mlflow_database,
            mlflow_artifacts=mlflow_artifacts,
        )
        if operational
        else None
    )
    with CampaignGraph(database, runtime=runtime) as graph:
        result = graph.resume(campaign_id, approve=approve, approved_by=approved_by)
    typer.echo(result.model_dump_json(indent=2))


@app.command("agent-cancel")
def agent_cancel(
    campaign_id: UUID, database: Path = Path("artifacts/control/campaigns.db")
) -> None:
    """Cancel a nonterminal checkpointed campaign."""
    with CampaignGraph(database) as graph:
        result = graph.cancel(campaign_id)
    typer.echo(result.model_dump_json(indent=2))


@app.command("export-report")
def export_report(
    specification: Path,
    evidence_root: Path,
    destination: Path,
) -> None:
    """Verify every cited artifact and export JSON plus Markdown."""
    report = EvidenceReport.model_validate_json(specification.read_text(encoding="utf-8"))
    write_report_bundle(report, EvidenceStore(evidence_root), destination)
    typer.echo(f"Wrote verified report bundle to {destination}")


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
    use_gpu: bool = typer.Option(False, help="Use CUDA for the bounded MLP only"),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    workspace_root: Path = Path("artifacts/workspaces"),
    mlflow_database: Path | None = None,
    mlflow_artifacts: Path = Path("artifacts/mlflow"),
) -> None:
    """Compile and execute one allowlisted experiment specification."""
    decoded_parameters = json.loads(parameters)
    if not isinstance(decoded_parameters, dict):
        raise typer.BadParameter("parameters must decode to a JSON object")
    manifest = _read_manifest(manifest_path)
    entry = _manifest_entry(manifest, task_id)
    loaded = load_task(entry, cache)
    spec = ExperimentSpec(
        dataset=_dataset_ref(entry),
        primary_metric=_primary_metric(entry.task_type),  # type: ignore[arg-type]
        model_family=family,  # type: ignore[arg-type]
        model_parameters=decoded_parameters,
        use_gpu=use_gpu,
        workspace=workspace,
    )
    engine = ExperimentEngine(workspace_root, _tracker(mlflow_database, mlflow_artifacts))
    record = engine.execute(spec, loaded, max_splits=max_splits)
    typer.echo(record.model_dump_json(indent=2))


@app.command("execute-isolated")
def execute_isolated(
    task_id: int,
    family: str,
    workspace: str,
    output_root: Path,
    parameters: str = typer.Option("{}", help="JSON object of bounded model parameters"),
    max_splits: int | None = typer.Option(None, min=1),
    use_gpu: bool = typer.Option(False, help="Expose only NVIDIA GPU 0 to an MLP worker"),
    cpu_cores: int = typer.Option(4, min=1, max=32),
    memory_gb: int = typer.Option(8, min=1, max=64),
    timeout_seconds: int = typer.Option(3_600, min=10, max=86_400),
    image: str = typer.Option("experimentforge-worker:dev"),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    control_root: Path = Path("artifacts/worker-requests"),
    outcome_output: Path | None = None,
) -> None:
    """Execute one specification inside the network-disabled Docker worker."""
    decoded_parameters = json.loads(parameters)
    if not isinstance(decoded_parameters, dict):
        raise typer.BadParameter("parameters must decode to a JSON object")
    entry = _manifest_entry(_read_manifest(manifest_path), task_id)
    spec = ExperimentSpec(
        dataset=_dataset_ref(entry),
        primary_metric=_primary_metric(entry.task_type),  # type: ignore[arg-type]
        model_family=family,  # type: ignore[arg-type]
        model_parameters=decoded_parameters,
        use_gpu=use_gpu,
        workspace=workspace,
        resources=ExperimentResources(
            cpu_cores=cpu_cores,
            memory_gb=memory_gb,
            timeout_seconds=timeout_seconds,
        ),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    outcome = DockerWorkerRunner(DockerWorkerPolicy(image=image)).run(
        WorkerRequest(spec=spec, max_splits=max_splits),
        control_root=control_root,
        manifest_file=manifest_path,
        cache_root=cache,
        output_root=output_root,
    )
    if outcome_output is not None:
        _write_json(outcome_output, outcome.model_dump(mode="json"))
    typer.echo(outcome.model_dump_json(indent=2))
    if outcome.exit_code != 0:
        raise typer.Exit(code=outcome.exit_code)


@app.command("replay-run")
def replay_run(
    task_id: int,
    source_workspace: str,
    replay_workspace: str,
    tolerance: float = typer.Option(1e-12, min=0),
    max_splits: int | None = typer.Option(None, min=1),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    workspace_root: Path = Path("artifacts/workspaces"),
) -> None:
    """Hash-verify and exactly replay a completed experiment specification."""
    entry = _manifest_entry(_read_manifest(manifest_path), task_id)
    loaded = load_task(entry, cache)
    replay = ExperimentEngine(workspace_root).replay(
        source_workspace,
        replay_workspace,
        loaded,
        tolerance=tolerance,
        max_splits=max_splits,
    )
    typer.echo(replay.model_dump_json(indent=2))
    if not replay.agreement:
        raise typer.Exit(code=1)


@app.command("optimize-task")
def optimize_task(
    task_id: int,
    family: str,
    workspace: str,
    trials: int = typer.Option(20, min=1, max=100),
    timeout_seconds: int = typer.Option(3_600, min=10, max=86_400),
    max_splits: int = typer.Option(3, min=1, max=100),
    seed: int = typer.Option(42, min=0),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    workspace_root: Path = Path("artifacts/workspaces"),
    mlflow_database: Path | None = None,
    mlflow_artifacts: Path = Path("artifacts/mlflow"),
) -> None:
    """Run or resume a seeded, single-worker, budgeted Optuna study."""
    manifest = _read_manifest(manifest_path)
    entry = _manifest_entry(manifest, task_id)
    loaded = load_task(entry, cache)
    base_spec = ExperimentSpec(
        dataset=_dataset_ref(entry),
        primary_metric=_primary_metric(entry.task_type),  # type: ignore[arg-type]
        model_family=family,  # type: ignore[arg-type]
        workspace=workspace,
    )
    engine = ExperimentEngine(workspace_root, _tracker(mlflow_database, mlflow_artifacts))
    summary = OptunaStudyRunner(engine).run(
        base_spec,
        loaded,
        StudyBudget(
            max_trials=trials,
            timeout_seconds=timeout_seconds,
            max_splits=max_splits,
            seed=seed,
        ),
    )
    typer.echo(summary.model_dump_json(indent=2))


@app.command("compare-runs")
def compare_runs(
    baseline: Path,
    challenger: Path,
    output: Path,
    practical_threshold: float = typer.Option(0.0, min=0),
    bootstrap_samples: int = typer.Option(2_000, min=100, max=100_000),
    seed: int = typer.Option(42, min=0),
) -> None:
    """Compare fold-aligned result artifacts with a paired bootstrap."""
    baseline_result = result_from_mapping(json.loads(baseline.read_text(encoding="utf-8")))
    challenger_result = result_from_mapping(json.loads(challenger.read_text(encoding="utf-8")))
    comparison = compare_results(
        baseline_result,
        challenger_result,
        practical_threshold=practical_threshold,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    _write_json(output, comparison.model_dump(mode="json"))
    typer.echo(comparison.model_dump_json(indent=2))


@app.command("benchmark-run")
def benchmark_run(
    partition: str = typer.Argument(..., help="development or locked"),
    output_root: Path = Path("artifacts/benchmarks"),
    max_splits: int = typer.Option(3, min=1, max=100),
    trials_per_family: int = typer.Option(4, min=1, max=100),
    study_timeout_seconds: int = typer.Option(1_800, min=10, max=86_400),
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    isolated: bool = typer.Option(False, help="Run every experiment in the bounded Docker worker"),
    worker_image: str = typer.Option("experimentforge-worker:dev"),
    control_root: Path = Path("artifacts/benchmark-worker-control"),
    freeze_path: Path = Path("data/benchmarks/benchmark-v2-freeze.json"),
) -> None:
    """Run or resume the fixed sequential multi-task benchmark protocol."""
    if partition not in {"development", "locked"}:
        raise typer.BadParameter("partition must be development or locked")
    protocol = BenchmarkProtocol(
        partition=partition,  # type: ignore[arg-type]
        max_splits=max_splits,
        trials_per_family=trials_per_family,
        study_timeout_seconds=study_timeout_seconds,
    )
    benchmark_output = output_root / protocol.protocol_id / partition
    engine = None
    if partition == "locked" or isolated:
        if partition == "locked":
            validate_benchmark_freeze(
                freeze_path,
                protocol=protocol,
                manifest_path=manifest_path,
                worker_image=worker_image,
                repository_root=Path.cwd(),
            )
        engine = IsolatedExperimentEngine(
            benchmark_output / "workspaces",
            runner=DockerWorkerRunner(
                DockerWorkerPolicy(
                    image=worker_image,
                    require_immutable_image=partition == "locked",
                )
            ),
            manifest_file=manifest_path,
            cache_root=cache,
            control_root=control_root / protocol.protocol_id / partition,
        )
    summary = BenchmarkRunner(
        manifest=_read_manifest(manifest_path),
        cache_root=cache,
        output_root=benchmark_output,
        protocol=protocol,
        engine=engine,
    ).run()
    typer.echo(summary.model_dump_json(indent=2, exclude={"tasks"}))
    if summary.failures:
        raise typer.Exit(code=1)


@app.command("benchmark-verify")
def benchmark_verify(
    benchmark_root: Path,
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    output: Path | None = None,
) -> None:
    """Fail closed unless a persisted benchmark evidence bundle fully reproduces."""
    verification = verify_benchmark_evidence(
        benchmark_root,
        manifest=_read_manifest(manifest_path),
    )
    if output is not None:
        _write_json(output, verification.model_dump(mode="json"))
    typer.echo(verification.model_dump_json(indent=2))


@app.command("benchmark-replay-champions")
def benchmark_replay_champions(
    benchmark_root: Path,
    manifest_path: Path = Path("data/manifests/benchmark-v1.json"),
    cache: Path = Path("data/cache"),
    worker_image: str = "experimentforge-worker:dev",
    control_root: Path = Path("artifacts/benchmark-replay-control"),
    freeze_path: Path = Path("data/benchmarks/benchmark-v2-freeze.json"),
    tolerance: float = 1e-12,
) -> None:
    """Run or resume isolated exact replays of all locked benchmark champions."""
    protocol = BenchmarkProtocol(partition="locked")
    validate_benchmark_freeze(
        freeze_path,
        protocol=protocol,
        manifest_path=manifest_path,
        worker_image=worker_image,
        repository_root=Path.cwd(),
    )
    summary = replay_benchmark_champions(
        benchmark_root,
        manifest=_read_manifest(manifest_path),
        cache_root=cache,
        engine=IsolatedExperimentEngine(
            benchmark_root / "workspaces",
            runner=DockerWorkerRunner(
                DockerWorkerPolicy(image=worker_image, require_immutable_image=True)
            ),
            manifest_file=manifest_path,
            cache_root=cache,
            control_root=control_root,
        ),
        tolerance=tolerance,
    )
    typer.echo(summary.model_dump_json(indent=2, exclude={"outcomes"}))
    if not summary.passed:
        raise typer.Exit(code=1)


@app.command("evaluate-locked")
def evaluate_locked(
    manifest: Path = Path("data/evaluation/manifest-v1.json"),
    output: Path = Path("artifacts/evaluation/locked-v1-summary.json"),
) -> None:
    """Execute every checksum-locked release case and persist case-level evidence."""
    summary = evaluate_suite(manifest)
    _write_json(output, summary.model_dump(mode="json"))
    typer.echo(summary.model_dump_json(indent=2, exclude={"results"}))
    if summary.passed != summary.total:
        raise typer.Exit(code=1)


@app.command("evaluate-repair-ablation")
def evaluate_repair_ablation_command(
    manifest: Path = Path("data/evaluation/manifest-v1.json"),
    output: Path = Path("artifacts/evaluation/repair-ablation-v1.json"),
    bootstrap_samples: int = typer.Option(10_000, min=1_000, max=100_000),
    seed: int = typer.Option(42, min=0),
) -> None:
    """Compare diagnosis/repair with a paired planner-only locked ablation."""
    summary = evaluate_repair_ablation(
        manifest, bootstrap_samples=bootstrap_samples, seed=seed
    )
    _write_json(output, summary.model_dump(mode="json"))
    typer.echo(summary.model_dump_json(indent=2, exclude={"cases"}))
    if not summary.beats_planner_only:
        raise typer.Exit(code=1)


@app.command("evaluate-contract-gates")
def evaluate_contract_gates_command(
    manifest: Path = Path("data/evaluation/manifest-v1.json"),
    output: Path = Path("artifacts/evaluation/contract-gates-v1.json"),
) -> None:
    """Measure the named release gates covered by the locked contract suite."""
    summary = evaluate_contract_gates(manifest)
    _write_json(output, summary.model_dump(mode="json"))
    typer.echo(summary.model_dump_json(indent=2))
    if not summary.covered_gates_pass:
        raise typer.Exit(code=1)


@app.command("evaluate-worker-boundary")
def evaluate_worker_boundary_command(
    worker_image: str,
    output: Path = Path("artifacts/evaluation/worker-boundary-v1.json"),
) -> None:
    """Run a live immutable-image least-authority and resource-boundary check."""
    result = evaluate_worker_boundary(worker_image)
    _write_json(output, result.model_dump(mode="json"))
    typer.echo(result.model_dump_json(indent=2))
    if not result.passed:
        raise typer.Exit(code=1)


@app.command("report-operations")
def report_operations(
    workspace_root: Path,
    workspace: str,
    outcome: Path,
    output: Path = Path("artifacts/evaluation/operations-v1.json"),
) -> None:
    """Verify a worker run and report latency, utilization, resources, and hosted cost."""
    report = build_operational_metrics_report(workspace_root, workspace, outcome)
    _write_json(output, report.model_dump(mode="json"))
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("verify-tracking")
def verify_tracking(
    workspace_root: Path,
    database: Path,
    output: Path = Path("artifacts/evaluation/tracking-v1.json"),
    experiment_name: str = "ExperimentForge",
) -> None:
    """Cross-verify immutable run artifacts with the MLflow-compatible SQLite store."""
    tracking_uri = f"sqlite:///{database.resolve().as_posix()}"
    report = evaluate_operational_tracking(
        workspace_root, tracking_uri, experiment_name=experiment_name
    )
    _write_json(output, report.model_dump(mode="json"))
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
