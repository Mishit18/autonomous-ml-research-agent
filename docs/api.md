# API reference

FastAPI generates the authoritative OpenAPI schema at `/openapi.json` and interactive local docs at
`/docs`. The service binds to loopback by default. Request/response behavior, status codes, trace
IDs, SSE event replay, artifact confinement, and the complete endpoint table are documented in
[`interfaces.md`](interfaces.md).

Minimal smoke:

```powershell
experimentforge-api
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/openapi.json | ConvertTo-Json -Depth 20
```

The API accepts typed campaign and comparison payloads only. It has no endpoint for arbitrary code,
shell commands, provider URLs, or worker-network enablement. This local v1 API does not include
authentication and must not be exposed directly to an untrusted network.
