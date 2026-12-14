# Operator interfaces

ExperimentForge exposes the same bounded research controls through a Python CLI, a loopback-only
FastAPI service, and a Streamlit operator UI. The interfaces orchestrate the checkpointed campaign
graph; they do not grant workers broader filesystem, process, or network permissions.

## Local startup

```powershell
experimentforge-api
python -m streamlit run src/experimentforge/ui.py --server.port 8501
```

The API defaults to `http://127.0.0.1:8000`. Enter that URL in the Streamlit sidebar. Production
deployment uses the Docker Compose service names instead of making the worker reachable directly.

For the reproducible CPU smoke deployment:

```powershell
docker compose up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health -UseBasicParsing
docker compose down
```

Compose binds only API port 8000 and UI port 8501 to host loopback. Both containers run as UID
65532 with a read-only root filesystem, all Linux capabilities dropped, and no-new-privileges.
The durable artifact volume is writable only where the API needs it. Experiment workers remain a
separate network-disabled execution boundary and publish no port.

## HTTP contract

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness check |
| `GET` | `/metrics` | Prometheus control-plane request and latency metrics |
| `POST` | `/campaigns` | Validate, start, and checkpoint a bounded campaign |
| `GET` | `/campaigns/{id}` | Read the durable campaign snapshot |
| `POST` | `/campaigns/{id}/resume` | Resume a paused campaign, optionally recording approval |
| `POST` | `/campaigns/{id}/cancel` | Persist cancellation of a non-terminal campaign |
| `GET` | `/campaigns/{id}/events` | Replay audited campaign events as server-sent events |
| `POST` | `/comparisons` | Compare compatible result artifacts statistically |
| `GET` | `/artifacts?prefix=&limit=` | Browse at most 1,000 confined artifact entries |
| `GET` | `/artifacts/{path}` | Download one confined artifact |

Request bodies reject unknown fields. Campaign identifiers are typed UUIDs. Artifact paths are
resolved beneath the configured artifact root and reject absolute paths and traversal. The API
never executes an arbitrary command or accepts arbitrary code.

`create_app(..., runtime=ResearchRuntime(...))` enables the complete operational graph through the
same HTTP contract. Without an injected runtime the API uses the explicitly tagged deterministic
semantic harness, which is appropriate for offline UI/CI demonstrations but is not presented as a
real model-fitting campaign. Operational CLI start/resume requires `--operational` and reconstructs
the isolated runtime from manifest, cache, artifact-root, control-root, and worker-image options.

For a native operational API, first materialize and checksum-verify the public cache and build or
pin the worker image, then set the validated runtime environment before starting the service:

```powershell
$env:EXPERIMENTFORGE_OPERATIONAL_ENABLED = "true"
$env:EXPERIMENTFORGE_OPERATIONAL_REASONING_PROVIDER = "mock" # or ollama
$env:EXPERIMENTFORGE_OPERATIONAL_WORKER_IMAGE = "sha256:<immutable-image-id>"
$env:EXPERIMENTFORGE_OPERATIONAL_MANIFEST_PATH = "data/manifests/benchmark-v1.json"
$env:EXPERIMENTFORGE_OPERATIONAL_CACHE_ROOT = "data/cache"
experimentforge-api
```

`/health` reports `execution_mode` so operators can distinguish the semantic smoke harness from an
operational model-fitting service. Operational startup reconstructs the Docker runner, local
MLflow store, and reasoning adapter from validated settings; none of those live objects enter a
checkpoint. The CPU Compose smoke intentionally remains semantic and does not mount the host Docker
socket into the API container. This preserves the worker trust boundary while native API/CLI mode
uses the local Docker daemon explicitly.

Every response carries an `X-Trace-ID`. A caller-supplied value is preserved when it is non-empty
and no longer than 128 characters; otherwise the API creates a UUID. Prometheus labels use route
templates rather than concrete campaign or artifact identifiers, preventing unbounded metric
cardinality. Metrics stay on the API port, so observability does not add an exposed service.

The event endpoint currently replays all persisted audit records followed by the current status.
This makes disconnect/reconnect deterministic and allows clients to use the audit sequence as an
event ID. Later releases may add tailing without changing the persisted event schema.

## Failure behavior

- Unknown campaigns and artifacts return `404`.
- Invalid or incompatible comparison payloads return `422`.
- Invalid terminal-state transitions or missing approval evidence return `409`.
- Unsafe artifact paths return `400`.
- Validation errors are handled before state mutation.

## Trust boundary

Only API and UI ports may be exposed. Dataset acquisition remains a separate checksum-pinned step.
Research execution is delegated to the allowlisted worker interface, whose container is non-root,
workspace-confined, resource-limited, and network-disabled. Hosted model access remains disabled
without credentials and governed by the atomic lifetime budget ledger and kill switch.
