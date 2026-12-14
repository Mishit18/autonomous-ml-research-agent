# Reasoning providers and cost controls

Ollama is the local default. Its adapter uses only the fixed loopback endpoint
`http://127.0.0.1:11434/api/chat`, requests non-streaming JSON constrained by the response model's
schema, and fixes temperature to zero and seed to 42. No remote URL can be supplied through a plan
or prompt.

GitHub CI explicitly overrides the provider to `mock`. `MockProvider` resolves exact registered
fixtures or an explicitly registered wildcard fixture and otherwise fails on unknown prompts,
making CI and replay independent of network access, model availability, and sampling behavior.

The operational graph sends only a canonical profile/baseline evidence envelope and requests typed
`PlanningAdvice`. Evidence is labelled untrusted. Advice must preserve the compiler's hypothesis IDs
exactly and may change narrative fields only; the provider cannot emit executable experiment
specifications. The deterministic compiler retains sole authority over dataset identity, folds,
preprocessing, models, parameters, resources, workspaces, and budgets. Validated advice and provider
identity are persisted beside the campaign for audit and idempotent recovery.

The hosted adapter is intentionally incomplete without user configuration:

- it is disabled by default;
- it rejects missing API keys;
- it rejects a missing injected transport, so a placeholder can never become an accidental call;
- it atomically reserves the maximum call cost before invoking the transport;
- failed transports release the reservation;
- successful calls settle actual cost before response validation, so invalid output is still
  accounted for;
- the shared ledger enforces a hard lifetime maximum of USD 5 and exposes a kill switch.

Concurrent-call tests hold one reservation open and prove a second call is rejected before its
transport runs. No hosted transport or API key is configured for release evidence, so its hosted
cost remains USD 0.
