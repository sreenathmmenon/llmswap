# LLMSwap provider platform Phase 3 report

Status: **implemented and validated locally on `v6-development`**
Date: **2026-08-06**
Release state: **not pushed, tagged, published, released, or exposed as a new
provider**

## Outcome

Phase 3 migrates the existing Perplexity and xAI provider classes from custom
OpenAI SDK base URLs to fixed declarative presets over LLMSwap's normalized
adapter and secure HTTP transport. Their existing constructor signatures,
environment-key precedence, provider names, request defaults, response shapes,
tool flow, async differences, CLI names, routing identities, and public imports
remain intact.

The public provider list remains exactly ten providers. OpenAI, Groq, and
Sarvam remain native. No Phase 4 provider, user-configurable endpoint, catalog
entry, model claim, or live-verification claim was added.

## Implemented architecture

```mermaid
flowchart LR
    U[LLMSwap provider API] --> F[SDK-shaped compatibility facade]
    F --> P[Immutable provider preset]
    F --> N[Normalized request]
    P --> A[OpenAI-compatible adapter]
    N --> A
    A --> T[Lazy reusable secure transport pool]
    T --> E[Fixed provider endpoint]
    E --> A
    A --> R[Normalized response / stream / safe error]
    R --> F
    F --> L[Existing LLMResponse contract]
```

The compatibility facade retains the narrow
`client.chat.completions.create(...)` tree used by the existing provider
classes. It does not route, discover models during construction, read endpoint
overrides, retry paid requests, or register providers.

### Request workflow

```mermaid
sequenceDiagram
    participant C as Customer
    participant P as Perplexity/xAI provider
    participant F as Compatibility facade
    participant A as Normalized adapter
    participant T as Secure pooled transport
    participant H as Fixed provider host

    C->>P: query/chat/tool/stream
    P->>F: legacy OpenAI-shaped arguments
    F->>F: validate and normalize
    F->>A: NormalizedRequest
    A->>T: bounded request or SSE stream
    T->>H: pinned host, no redirects/proxy/retries
    H-->>T: response or stream
    T-->>A: bounded HTTP data
    A-->>F: normalized response/events/error
    F-->>P: sanitized SDK-shaped value
    P-->>C: existing LLMResponse/string stream
```

## Provider decisions

### Perplexity migrated

- Fixed endpoint: `https://api.perplexity.ai/chat/completions`.
- Constructor key precedence and missing-key message are unchanged.
- Query and chat retain `max_tokens=4000` and `temperature=0.7`.
- Missing usage still becomes zero input/output tokens.
- `citations` and `search_results` are now safely retained in response metadata
  through a declarative response-field allowlist; arbitrary response fields are
  dropped.
- Model discovery remains disabled for this preset.

### xAI migrated

- Fixed endpoint: `https://api.x.ai/v1/chat/completions`.
- Sync key precedence still supports explicit key, `XAI_API_KEY`, then the
  legacy `GROK_X_AI_API_KEY`; async behavior remains unchanged.
- Sync request limits remain 1,000 tokens and the prior 20-second timeout;
  async query/stream limits remain 4,000 tokens.
- Existing text, chat, tool-call, finish-reason, usage, null-content, and
  text-only async stream behavior is preserved.
- Tool metadata retains a sanitized SDK-shaped compatibility response rather
  than a raw HTTP body.

### Groq evaluated and kept native

The Groq candidate preset was exercised through the common adapter against the
deterministic server. Opaque model IDs containing `/`, exact request fields,
text, usage, tools, and tool arguments match the native provider contract.

Groq remains on its native SDK in Phase 3. A later cutover needs deeper Groq
rate-limit/error/stream fixtures and an explicit decision about direct native
SDK object compatibility. Keeping it native now avoids turning a successful
protocol comparison into an unreviewed public-client type change.

### OpenAI and Sarvam kept native

OpenAI retains native handling for current completion-token parameters,
GPT-5-family reasoning behavior, and its SDK response surface.

Sarvam chat and translation are tested as distinct native endpoints and
payloads in both sync and async paths. The historical `query()` model-name
translation branch remains only for backward compatibility; it is not encoded
as an OpenAI-compatible preset or advertised as a provider-wide chat
capability. A future Sarvam-native adapter should expose translation as an
explicit capability before removing that legacy shim.

## Compatibility bridge

The bridge preserves the message forms used by public chat methods, including:

- system, developer, user, assistant, tool, and legacy function roles;
- nullable assistant content and legacy `function_call` fields;
- tool-call and tool-result histories;
- multipart image content, including image `detail`;
- `stop=None`, opaque model IDs, sampling fields, tools, and JSON Schema output;
- response null content, original finish reasons, usage, and allowlisted
  provider fields.

Compatibility responses support attribute access plus `model_dump()` and
`to_dict()`. The xAI tool `raw_response` is intentionally sanitized and is not
an instance of the OpenAI SDK model. The complete OpenAI client surface
(`with_options`, every typed SDK argument, and SDK type identity) is not a
public promise of this internal bridge; supported LLMSwap provider methods are
covered by golden and wire tests.

Non-stream requests explicitly encode `"stream": false`. This is valid for the
provider protocol and is covered by exact-wire fixtures, though the former SDK
omitted the field when its default was false.

## Lifecycle and security

- Transports are lazy: constructing, probing, or replacing an unused provider
  performs no DNS lookup and opens no client pool.
- A provider reuses one bounded HTTPX pool across calls. Sync first-use pool
  creation is lock-protected for concurrent callers.
- Facades and migrated providers expose idempotent close methods. `LLMClient`
  and `AsyncLLMClient` expose close/context-manager lifecycle methods.
- Sync provider switches close the previous provider. Async switches retain
  ownership of prior providers until async client close; failed async fallback
  candidates are closed immediately.
- Closing an outer xAI or `AsyncLLMClient` stream deterministically closes its
  nested response iterator. Cancellation is re-raised and never becomes a
  fallback-triggering provider failure.
- Hosts and paths come only from immutable built-in presets. Environment or
  request data cannot replace endpoints, authentication headers, or normalized
  request fields.
- Redirects, environment proxies, transport retries, raw error bodies, and
  credential-bearing extension fields remain disabled.
- Public errors retain legacy exception families while carrying only fixed,
  secret-safe messages. The deterministic 400/401/403/404/408/409/422/429/5xx
  matrix and recursive exception-chain canaries are covered.

## Validation evidence

| Check | Result |
|---|---|
| Phase 3 compatibility/native focused tests | **34 passed** |
| Provider-platform suite | **263 passed** |
| Full repository tests | **410 passed, 7 skipped** |
| Coverage | **53.51%**; enforced floor remains 32% |
| Changed-file Black check | **pass** |
| New provider-platform Ruff scope | **pass** |
| Provider-platform mypy | **pass** |
| Compileall | **pass** |
| Bandit medium/high | **no findings** |
| `pip-audit --local` | **no known vulnerabilities**; editable LLMSwap is not a PyPI dependency |
| sdist and wheel build | **pass** |
| Twine metadata check | **pass** |
| Wheel contents check | **pass** |
| Clean wheel install/import | **pass on Python 3.9.6** |
| Diff whitespace check | **pass** |

All deterministic tests use mocks or the loopback conformance server. No API
key from `~/.env` was loaded and no paid/public provider request was made.

## Public-surface evidence

- Registry, factory names, current ten-provider list, CLI choices, configuration
  migrations, routing, Best Answer, MCP, verification, and Arena contracts pass
  unchanged.
- Direct `PerplexityProvider`, `XAIProvider`, `AsyncPerplexityProvider`, and
  `AsyncXAIProvider` imports and constructor signatures remain available.
- Existing OpenAI/Groq/Sarvam native paths remain covered.
- The built wheel includes the compatibility bridge and preset package and
  imports them on the minimum supported Python runtime.

## Deferred work

- Authorized live smoke tests are still required before any provider/model is
  marked `verified`.
- A complete Groq migration requires its own approval after deeper native SDK
  compatibility and provider-specific error/rate-limit evidence.
- Sarvam translation should become an explicit normalized native capability in
  a later native-adapter phase; the legacy model-name branch cannot be removed
  without a deprecation cycle.
- Phase 4 provider expansion, dynamic deployments, endpoint configuration,
  catalog unification, release work, push, tag, and publication are not part of
  this implementation.

No release, tag, push, or publication was performed.
