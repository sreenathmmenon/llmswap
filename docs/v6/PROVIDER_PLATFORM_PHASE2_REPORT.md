# LLMSwap provider platform Phase 2 report

Status: **implemented and validated locally on `v6-development`**  
Date: **2026-08-05**  
Release state: **not pushed, tagged, published, released, or exposed as a new
provider**

## Outcome

Phase 2 adds one internal OpenAI-compatible protocol adapter, bounded sync and
async streaming transports, DNS-to-connect pinning, and a deterministic local
HTTP/SSE conformance server. It proves the reusable protocol path without
adding a provider preset, advertising a new provider, or migrating any of the
ten existing providers.

The current public registry, CLI provider choices, clients, routing, Best
Answer, Arena, and direct provider imports remain unchanged. Model discovery is
an explicit `list_models()` call and never occurs during configuration loading
or adapter construction.

## Implemented architecture

```mermaid
flowchart LR
    R[NormalizedRequest] --> C[OpenAI-compatible codec]
    C --> J[Deterministic JSON body]
    J --> T{Bounded transport}
    T -->|sync| S[Sync HTTP / SSE]
    T -->|async| A[Async HTTP / SSE]
    S --> P[Validated literal IP]
    A --> P
    P --> E[Approved endpoint]
    E --> N[Normalized response / stream / safe error]
```

The codec owns protocol translation only. Deployment selection, provider
marketing metadata, model prices, routing, retries, and public provider
registration remain outside the adapter.

## Production changes

### Protocol adapter

- `llmswap/provider_platform/adapters/base.py`
- `llmswap/provider_platform/adapters/openai_compatible.py`
- `llmswap/provider_platform/adapters/__init__.py`

The adapter provides native synchronous and asynchronous methods for:

- chat-completions generation and streaming;
- system, user, assistant, and tool-result messages;
- text and multipart URL-referenced image/audio content;
- zero, one, multiple, and parallel tool calls with opaque argument text;
- JSON Schema response-format request mapping and refusal preservation;
- full, absent, and partial token usage;
- normalized finish reasons and provider-namespaced response fields;
- optional `/v1/models` discovery;
- safe HTTP, transport, malformed-response, timeout, and cancellation behavior.

`OpenAICompatibleConfig` declares the deployment alias, runtime authentication
header, endpoint paths, extra non-secret headers and request fields, parameter
aliases, unsupported normalized fields, provider namespace, usage-trailer
behavior, and stream completion rule. Core or aliased fields cannot be silently
overwritten, alias destinations must be unique, and credentials are rejected
from generic extension fields.

The API key is a runtime-only, non-repr field. Persisted configuration continues
to store only credential references. The adapter is not re-exported from the
top-level `llmswap` package while its public compatibility is still under
review.

### Secure transport and streaming

- `llmswap/provider_platform/transport.py`
- `tests/provider_platform/test_transport_security.py`
- `tests/provider_platform/test_transport_streaming.py`

Each production request resolves the original hostname under a bounded resolver
budget, validates every returned address, chooses one validated address, and
passes only that literal IP to the lower HTTP transport. The original HTTP Host
header and TLS SNI hostname are preserved for virtual hosting and certificate
verification. A second DNS lookup cannot occur between validation and connect.

Configuration loading performs URL/literal validation but no DNS lookup. Sync
and async resolver waits honor the connect bound. Timed-out operating-system
resolver work runs only in daemon threads behind a global four-worker ceiling,
so it cannot block interpreter shutdown or grow without bound and can never
reach the connection transport after cancellation.

Additional controls include:

- redirects and environment proxy inheritance disabled;
- deterministic UTF-8 JSON serialization across supported HTTPX versions;
- `Accept-Encoding: identity` plus rejection of compressed responses before
  consumption, preventing decompression from bypassing byte limits;
- limits for buffered bodies, total stream bytes, individual chunks, and SSE
  lines;
- strict UTF-8 stream decoding;
- deterministic response closure on success, early exit, exception, timeout,
  and caller cancellation;
- secret-safe transport and adapter failures without raw provider bodies.

### Deterministic conformance server

- `tests/provider_platform/conformance/server.py`
- `tests/provider_platform/conformance/test_server.py`

The test-only server binds to ephemeral IPv4 loopback, reads no environment
credentials, performs no external calls, records exact method/path/header/body
data, and shuts down through a context manager. Its 29 scenarios cover text,
Unicode, usage variants, tools, structured output/refusal/schema rejection,
SSE text/tool/usage streams, malformed and early-closed streams, delay,
oversized bodies/lines, fixed secret canaries, request IDs, retry metadata,
HTML/empty/invalid JSON, and the required HTTP status families.

## Conformance evidence

The end-to-end adapter tests use the real loopback server and the production
sync/async transports. They assert:

- exact deterministic outgoing JSON, approved path, authentication, extension
  headers, identity encoding, multipart content, tools, tool results, schema,
  sampling fields, and opaque model IDs;
- no network request for invalid aliases, unsupported fields, or extension
  collisions;
- sync/async equality for normalized complete responses, discovery results, and
  every stream event;
- terminal stream errors that are never followed by content or completion;
- real delayed-SSE read timeout and caller cancellation;
- safe categories for 400, 401, 403, 404, 408, 409, 422, 429, and 5xx status
  responses, including HTML bodies;
- malformed successful values always become `NormalizedError` records rather
  than raw `TypeError` or `ValueError` exceptions;
- provider bodies, API keys, secret-like request IDs, and provider codes do not
  enter serialized diagnostics.

Final numeric test/package evidence is recorded below after the complete gate
run; all tests are deterministic and make no paid or public provider calls.

## Security decisions and intentional trade-offs

- A request uses the first validated DNS answer only. It does not replay a POST
  automatically against alternate IPv4/IPv6 answers because an ambiguous first
  attempt could duplicate a paid generation. Deployment health/failover policy
  belongs to a later routing phase.
- Compressed provider responses are rejected instead of implementing a second
  bounded decompressor in this phase.
- Structured-output repair is not automatic. Phase 2 maps schemas and preserves
  provider refusals/errors; silently repairing provider output could violate a
  strict schema or alter meaning. A future repair policy requires its own bound,
  validation contract, and owner approval.
- Host/SNI preservation is proven at the HTTPX/httpcore request boundary. A
  hosted multi-version real-TLS matrix remains part of Phase 7 hardening.
- No live-provider result is claimed, so this work does not make any provider or
  model `verified`.

## Validation evidence

| Check | Result |
|---|---|
| Adapter + transport + conformance focused tests | **123 passed** |
| Provider-platform suite | **219 passed** |
| Full repository tests | **366 passed, 7 skipped** |
| Coverage | **50.12%**; enforced floor remains 32% |
| Phase 2 Black check | **pass** |
| Phase 2 Ruff | **pass** |
| Provider-platform mypy | **pass** |
| Sync/async transport protocol mypy assignment | **pass** |
| Compileall | **pass** |
| Bandit medium/high | **no findings** |
| `pip-audit --local` | **no known vulnerabilities**; editable LLMSwap is not a PyPI dependency |
| sdist and wheel build | **pass** |
| Twine metadata check | **pass** |
| Wheel contents check | **pass** |
| Clean wheel install/import | **pass on Python 3.9.6** |
| Diff whitespace check | **pass** |

Repository-wide Black currently reports 29 pre-existing example/demo files
that would be reformatted. Phase 2 production and test files are Black-clean;
no unrelated example file was modified and no quality gate was weakened.

## Compatibility evidence

- No provider definition, preset, registry entry, CLI choice, default model, or
  marketing claim was added.
- No existing provider class was migrated to the new codec.
- Existing sync/async client constructor signatures and direct imports remain
  unchanged.
- Config schema v4 and legacy v5.5/v5.6/v5.7/v6rc migrations remain green.
- Current routing profiles, Best Answer target syntax, MCP behavior, provider
  JSON, and Arena model envelope remain under their Phase 0 golden contracts.
- The built wheel contains and imports the new internal adapter on the minimum
  supported Python 3.9 runtime.

## Remaining Phase 3 gate

Phase 3 is not authorized by this report. It would migrate existing providers
without expanding the public list, beginning with Perplexity and xAI, only
after wire-level golden parity. It must retain direct imports and client/CLI
behavior, add per-provider incompatibility fixtures, and keep live tests opt-in.

No release, tag, push, or publication is part of Phase 2.
