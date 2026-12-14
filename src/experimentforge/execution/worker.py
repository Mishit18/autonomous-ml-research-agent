"""Minimal container entrypoint for one allowlisted experiment request."""

from __future__ import annotations

import argparse
from pathlib import Path

from experimentforge.data.loader import load_task
from experimentforge.data.openml import DatasetManifest
from experimentforge.execution.engine import ExperimentEngine
from experimentforge.execution.sandbox import WorkerRequest


def execute_request(
    request_path: Path, manifest_path: Path, cache_root: Path, output_root: Path
) -> None:
    request = WorkerRequest.model_validate_json(request_path.read_text(encoding="utf-8"))
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    matches = [entry for entry in manifest.entries if entry.task_id == request.spec.dataset.task_id]
    if len(matches) != 1:
        raise RuntimeError("request task must resolve to exactly one pinned manifest entry")
    task = load_task(matches[0], cache_root)
    record = ExperimentEngine(output_root).execute(
        request.spec, task, max_splits=request.max_splits
    )
    print(record.model_dump_json())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    execute_request(arguments.request, arguments.manifest, arguments.cache, arguments.output)


if __name__ == "__main__":
    main()
