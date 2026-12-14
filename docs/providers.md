# Reasoning providers and cost controls

Ollama is the local default. Its adapter uses only the fixed loopback endpoint
`http://127.0.0.1:11434/api/chat`, requests non-streaming JSON constrained by the response model's
schema, and fixes temperature to zero and seed to 42. No remote URL can be supplied through a plan
or prompt.

GitHub CI explicitly overrides the provider to `mock`. `MockProvider` resolves only pre-registered
prompt/response fixtures and fails on every unknown prompt, making CI and replay independent of
network access, model availability, and sampling behavior.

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
