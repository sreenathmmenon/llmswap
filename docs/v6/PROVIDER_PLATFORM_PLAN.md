# LLMSwap provider platform expansion plan

Status: **Phase 0 through Phase 3 implemented locally on `v6-development`;
Phase 4+ await separate owner approval**
Audit date: **2026-08-06**
Target: post-v6 provider platform work; no release version is assigned yet.

The owner authorized Phase 0 and Phase 1 on 2026-08-05, then explicitly
authorized Phase 2 and the pending Phase 3 work after reviewing each stop.
Implementation and validation evidence is recorded in
[`PROVIDER_PLATFORM_PHASE1_REPORT.md`](PROVIDER_PLATFORM_PHASE1_REPORT.md).
Phase 2 evidence is in
[`PROVIDER_PLATFORM_PHASE2_REPORT.md`](PROVIDER_PLATFORM_PHASE2_REPORT.md).
Phase 3 evidence is in
[`PROVIDER_PLATFORM_PHASE3_REPORT.md`](PROVIDER_PLATFORM_PHASE3_REPORT.md).
This document does not authorize Phase 4+, a release, a tag, a push, or
publication.

## Executive decision

LLMSwap should not add one handwritten class for every new provider or model.
It should become a provider platform with:

1. one normalized request and response contract;
2. reusable protocol adapters, beginning with OpenAI-compatible HTTP;
3. declarative provider presets for endpoints, authentication, and quirks;
4. a model catalog that separates a model family from the places that serve it;
5. model-level, evidence-backed capabilities instead of provider-wide guesses;
6. one factory used by sync, async, routing, diagnostics, CLI, and Arena;
7. conformance tests that every adapter and preset must pass before it is called
   supported.

This is the shortest maintainable path to GLM, DeepSeek, Kimi, open-weight
deployments, local inference servers, LiteLLM, OpenRouter, and future providers.
The first production-grade expansion is a medium-to-large refactor, not a model
list update.

## What was audited

The current product has ten provider implementations: Anthropic, OpenAI,
Gemini, Cohere, Perplexity, IBM watsonx, Groq, Ollama, xAI, and Sarvam.

Provider behavior and metadata currently span at least these areas:

| Area | Current files | Finding |
|---|---|---|
| Sync adapters | `llmswap/providers.py` (1,506 lines) | Ten handwritten classes; several repeat the OpenAI chat-completions shape. |
| Async adapters | `llmswap/async_providers.py` (790 lines) | A second implementation hierarchy with different feature coverage and error behavior. |
| Client construction | `llmswap/client.py`, `llmswap/async_client.py` | Two explicit `if/elif` factories; a provider must be wired twice. |
| Provider metadata | `llmswap/provider_registry.py` | One static provider-level record mixes defaults, capabilities, SDK class names, and credentials. |
| Routing | `llmswap/routing.py`, `llmswap/runtime.py` | Fixed provider orders and provider-wide booleans; no deployment health or model-level capability data. |
| Configuration | `llmswap/config.py` | Defaults are copied into user config; schema version 3 needs a safe migration path. |
| Discovery and health | `llmswap/verification.py`, `llmswap/doctor.py`, `llmswap/app.py` | Credential, dependency, Ollama, and live-check rules are partly hard-coded in three places. |
| Model catalog and Arena | `llmswap/web/models.py`, `llmswap/web/app.py` | A second model catalog plus hard-coded model checkboxes and model-to-provider inference. |
| Best Answer | `llmswap/best_answer.py` | Target validation is tied directly to the static registry. |
| Pricing | `llmswap/metrics/cost_estimator.py` | Pricing is separate from the model catalog and can drift from routing metadata. |
| Packaging | `pyproject.toml` | Several provider SDKs are mandatory even when the user does not use those providers. |
| Tests and CI | `tests/`, `.github/workflows/` | Tests cover current behavior but there is no provider conformance suite or opt-in live provider matrix. |

The central provider-related production surface is about 9,400 lines across 13
files before counting `llmswap/web/app.py`, tests, docs, MCP, analytics, and
other workspace behavior. Adding providers directly to the current design would
multiply drift between sync and async behavior and between SDK and Arena.

## Product boundary

LLMSwap should be able to use all of these shapes without pretending they are
the same thing:

- a model vendor's native API, such as Anthropic or Gemini;
- a hosted inference provider serving many model families, such as Together or
  Fireworks;
- a meta-provider/router, such as OpenRouter or a customer's LiteLLM proxy;
- a customer-owned deployment, such as vLLM, SGLang, LM Studio, or llama.cpp;
- a specialized capability endpoint, such as translation, embeddings, image,
  audio, or reranking.

The first expansion remains BYOK and local-first. A hosted LLMSwap control
plane, hosted key vault, billing reseller, or marketplace is a different
product and is not in this plan.

## Target concepts

### Provider definition

A provider definition describes a brand or service: stable ID, display name,
protocol, credential references, known endpoint, dependency requirements,
documentation URL, and whether its endpoint is fixed or customer supplied.

### Deployment

A deployment is the actual destination for a request. It contains a unique
alias, provider definition, base URL, authentication reference, locality/trust
settings, region, optional organization/project fields, and routing controls.
There may be multiple deployments for one provider.

Examples:

- `openai-prod` uses the OpenAI provider and OpenAI's fixed public endpoint;
- `company-litellm` uses the LiteLLM preset and a company-owned URL;
- `gpu-vllm` uses the vLLM preset on loopback or an explicitly allowed private
  host;
- `openrouter` uses a hosted router and can expose models from many vendors.

### Model record

A model record describes an opaque provider model ID plus display metadata,
model family, lifecycle, modalities, context/output limits, pricing evidence,
capabilities, source, and last verification time. A model is not a provider.

The public target syntax remains `deployment:model-id`, splitting only on the
first colon. This preserves model IDs containing `/` or additional colons, such
as `groq:openai/gpt-oss-120b` and `ollama:qwen3.5:9b`. Existing
`provider:model` targets remain valid because built-in deployment aliases use
the current provider names.

### Capability evidence

Capabilities belong to a deployment/model pair, not only to a provider. Each
capability is tri-state (`supported`, `unsupported`, or `unknown`) and records
its source:

- built-in declaration;
- remote catalog declaration;
- runtime discovery;
- conformance verification;
- user override.

At minimum the schema must represent chat, streaming, tools, JSON/structured
output, vision input, audio input/output, embeddings, reranking, image
generation, reasoning controls, and specialized endpoints. Routing must fail
closed when a required capability is unknown.

### Protocol adapter

A protocol adapter translates LLMSwap's normalized contract to one wire
protocol. It must not contain marketing metadata, routing order, or model
prices. The initial protocol families are:

- `openai-compatible`;
- `anthropic-messages`;
- `google-generate-content`;
- `cohere-chat`;
- `watsonx-generate`;
- `ollama-native` during migration;
- `sarvam-specialized` for non-chat endpoints.

OpenAI-compatible does not mean identical. A provider preset can declare
authentication header, fixed/requestable base URL, supported endpoints,
parameter aliases, unsupported fields, extra headers, usage format quirks, and
model discovery behavior. Code hooks are allowed only for behavior that cannot
be represented declaratively.

## Architecture

```mermaid
flowchart LR
    U[SDK / CLI / Arena / MCP] --> R[Normalized request]
    R --> P[Data policy]
    P --> RT[Capability and policy router]
    RT --> C[(Unified catalog)]
    RT --> D[Selected deployment + model]
    D --> F[Provider factory]
    F --> A{Protocol adapter}
    A -->|OpenAI compatible| O[Shared HTTP codec]
    A -->|Native| N[Native protocol codec]
    O --> T[Secure sync/async transport]
    N --> T
    T --> E[Provider endpoint]
    E --> Z[Normalized response / stream / error]
    Z --> U
```

```mermaid
erDiagram
    PROVIDER_DEFINITION ||--o{ DEPLOYMENT : configures
    DEPLOYMENT ||--o{ DEPLOYED_MODEL : serves
    MODEL_FAMILY ||--o{ DEPLOYED_MODEL : identifies
    DEPLOYED_MODEL ||--o{ CAPABILITY_EVIDENCE : has
    DEPLOYED_MODEL ||--o{ PRICE_RECORD : may_have

    PROVIDER_DEFINITION {
        string id
        string protocol
        string credential_ref
        string endpoint_policy
    }
    DEPLOYMENT {
        string alias
        string provider_id
        string base_url
        string trust_mode
        string routing_owner
    }
    DEPLOYED_MODEL {
        string deployment_alias
        string provider_model_id
        string family_id
        string lifecycle
    }
```

## Request workflow

```mermaid
sequenceDiagram
    participant U as Caller
    participant C as Catalog
    participant R as Router
    participant F as Factory
    participant A as Adapter
    participant E as Endpoint

    U->>C: target or routing requirements
    C-->>R: eligible deployments/models + evidence
    R->>R: apply data, capability, cost and health constraints
    R-->>U: explainable route (or fail closed)
    R->>F: deployment + model
    F->>A: instantiate protocol with secure transport
    A->>E: normalized request translated to wire request
    E-->>A: response, stream, usage or error
    A-->>U: normalized result + route/deployment evidence
```

## Routing ownership for LiteLLM and OpenRouter

Nested routers can retry the same prompt unexpectedly, obscure the actual
provider, and make cost and data residency claims inaccurate. Every deployment
therefore declares one routing owner:

- `llmswap`: LLMSwap chooses a concrete model/deployment and owns retries and
  fallbacks. This is the default.
- `upstream`: OpenRouter/LiteLLM chooses the downstream route. LLMSwap reports
  downstream provider identity as unknown unless the upstream response supplies
  it, does not claim exact residency, and does not perform transparent
  cross-provider retries after an ambiguous upstream failure.

Budget, retry, timeout, and data-policy evidence must state which layer owns
each decision.

## Proposed code layout

New modules are proposed names, not yet public API commitments.

```text
llmswap/
  provider_platform/
    contracts.py              # normalized request, response, stream, error
    definitions.py            # provider/deployment/model/capability schemas
    factory.py                # one sync/async construction path
    transport.py              # secure httpx sync and async transports
    errors.py                 # wire-error normalization and safe messages
    adapters/
      base.py
      openai_compatible.py
      anthropic.py
      google.py
      cohere.py
      watsonx.py
      ollama.py
      sarvam.py
    presets/
      builtins.yaml           # data only; schema validated at build/test time
    catalog/
      registry.py
      merge.py
      discovery.py
      lifecycle.py
      pricing.py
```

Tests should mirror the structure:

```text
tests/provider_platform/
  conformance/
  fixtures/
  test_contracts.py
  test_factory.py
  test_transport_security.py
  test_openai_compatible.py
  test_presets.py
  test_catalog.py
  test_catalog_migration.py
  test_routing_integration.py
  test_sync_async_parity.py
  live/
```

## Existing file impact

| Existing file | Required change | Size/risk |
|---|---|---|
| `llmswap/provider_registry.py` | Become a compatibility facade over definitions/catalog; preserve current imports for at least one major release. | High, central |
| `llmswap/providers.py` | Move adapters incrementally; leave deprecated re-exports/wrappers for direct imports. | High |
| `llmswap/async_providers.py` | Replace duplicated protocol logic with shared codecs and async transport; preserve class aliases during migration. | High |
| `llmswap/client.py` | Replace provider `if/elif` factory; accept deployment aliases/base URL/key reference without weakening existing API. | High |
| `llmswap/async_client.py` | Use the same factory and normalized features; close sync/async parity gaps. | High |
| `llmswap/routing.py` | Route deployment/model records using capability evidence; make profiles extensible rather than fixed ten-provider tuples. | High |
| `llmswap/runtime.py` | Carry deployment identity, upstream routing ownership, and normalized evidence through results and fallback. | Medium |
| `llmswap/config.py` | Schema v4 migration for deployments and catalog while preserving v3 provider/model choices and backups. | High |
| `llmswap/verification.py` | Use adapter health/discovery hooks; distinguish credential, endpoint, model, and capability verification. | Medium |
| `llmswap/doctor.py` | Derive credentials/dependencies from definitions; remove its separate provider-module table. | Medium |
| `llmswap/app.py` | Dynamic CLI provider/deployment choices, `models`/`deployments` commands, and no provider-specific status branches. | High |
| `llmswap/best_answer.py` | Parse deployment targets and enforce cross-deployment sharing policy. | Medium |
| `llmswap/web/models.py` | Replace duplicate catalog and provider inference with the shared catalog. | High |
| `llmswap/web/app.py` | Render model choices from the API; remove hard-coded checkboxes/model IDs. | High |
| `llmswap/metrics/cost_estimator.py` | Read versioned price records; represent unknown prices instead of treating them as zero. | Medium |
| `llmswap/workspace/learnings_tracker.py` | Remove hard-coded provider/model fallback. | Low |
| `llmswap/__init__.py` | Export only stable public platform types after compatibility review. | Low |
| `pyproject.toml` | Move native SDKs to provider extras where compatibility permits; add preset/catalog package data. | Medium |
| `.github/workflows/*` | Add conformance, schema validation, live-smoke, and compatibility jobs; remove non-blocking core checks. | Medium/high |
| `README.md`, `MODEL_SUPPORT.md`, `SECURITY.md`, release docs | Document support levels, deployments, endpoint trust, migration, and verified model dates. | Medium |

## Delivery plan and estimates

Estimates are engineering effort for one experienced contributor, including
tests and review fixes. They are ranges, not release dates. Work should be
delivered as small reviewable PRs, and every phase must preserve the existing
ten-provider public behavior unless a deprecation is explicitly approved.

### Phase 0 — freeze contracts and capture golden behavior

Effort: **3–5 engineer-days**
Change: **5–8 test/fixture files; negligible production code**

- Record normalized golden responses/errors for all ten providers.
- Record current SDK constructors, direct class imports, CLI output shape,
  config v3 fixtures, routing decisions, Best Answer targets, and Arena API.
- Define normalized request/response/stream/error contracts and support levels:
  `verified`, `compatible`, `experimental`, `deprecated`.

Exit gate: the golden suite fails when any existing public behavior changes
without an intentional compatibility fixture update.

### Phase 1 — definitions, deployments, factory, and secure transport

Effort: **7–10 engineer-days**
Change: **8–12 production files, 1,200–1,900 lines; 8–12 test files,
1,500–2,300 lines**

- Add typed provider, deployment, model, capability, and price records.
- Add one provider factory for sync and async clients.
- Add secure `httpx` transports with common timeout, connection pooling,
  cancellation, redirect, proxy, size-limit, and secret-redaction behavior.
- Keep the existing registry and provider classes as facades.
- Add config v4 reader/migration but do not rewrite a valid file until a change
  must be saved; retain the existing recovery backup behavior.

Exit gate: existing provider tests and config migration tests remain green; no
new provider is exposed yet.

### Phase 2 — OpenAI-compatible protocol adapter

Effort: **7–11 engineer-days**
Change: **5–8 production files, 1,200–2,000 lines; 10–15 conformance/fixture
files, 2,000–3,200 lines**

- Implement chat, streaming, tool calls, structured output, usage, finish
  reasons, timeouts, cancellation, and normalized errors.
- Support declarative auth headers, endpoint paths, parameter differences,
  extra request fields, and response quirks.
- Support `/v1/models` discovery where available; discovery is never required
  for explicit model use.
- Keep provider model IDs opaque and preserve provider-specific fields under a
  namespaced escape hatch.

Exit gate: the protocol conformance suite passes identically for sync and async
against a deterministic local HTTP/SSE test server.

Implementation status: **complete locally on 2026-08-05**. The adapter remains
internal and no provider preset, public provider, or existing-provider migration
was added. See
[`PROVIDER_PLATFORM_PHASE2_REPORT.md`](PROVIDER_PLATFORM_PHASE2_REPORT.md).

### Phase 3 — migrate existing providers without expanding the public list

Effort: **7–10 engineer-days**
Change: **10–15 files; approximately 800–1,400 new lines and 700–1,200 deleted
duplicate lines; 1,200–2,000 test lines**

- First migrate Perplexity and xAI to presets because they already use the
  OpenAI SDK with a custom base URL.
- Then evaluate Groq chat against the common adapter while retaining any Groq
  extensions separately.
- Keep OpenAI native optimizations behind the same normalized contract.
- Migrate native adapters one at a time only after golden parity.
- Treat Sarvam chat and Sarvam translation as separate capabilities; do not
  infer translation behavior from a chat model name.

Exit gate: every existing provider passes its golden, conformance, SDK, async,
CLI, routing, verification, and Arena tests. Live tests are opt-in and must pass
before a provider is marked `verified`.

Implementation status: **complete locally on 2026-08-06**. Perplexity and xAI
now use fixed declarative presets through the shared adapter; Groq was evaluated
and intentionally remains native, as do OpenAI and Sarvam. No provider was
added or marked verified. See
[`PROVIDER_PLATFORM_PHASE3_REPORT.md`](PROVIDER_PLATFORM_PHASE3_REPORT.md).

### Phase 4 — first expansion batch

Effort: **6–9 engineer-days**
Change: **1 preset data file plus 6–10 catalog/doc/test files, 1,200–2,000 lines**

Add presets in this order:

1. LiteLLM proxy and OpenRouter interoperability;
2. DeepSeek, Z.AI/GLM, Kimi, and Mistral;
3. Together, Fireworks, and Hugging Face Inference Providers;
4. vLLM, SGLang, LM Studio, and llama.cpp local/customer deployments.

Each preset is initially `experimental`, becomes `compatible` after mock
conformance, and becomes `verified` only after an authorized live smoke test.
No API key is read from `~/.env` in automated tests, logs, or fixtures.

Exit gate: every advertised preset has a completed row in the provider test
matrix below and its official documentation source in the catalog.

### Phase 5 — unified catalog, routing, cost, CLI, and Arena

Effort: **9–14 engineer-days**
Change: **12–18 production files, 1,800–3,000 lines; 12–18 test files,
2,000–3,200 lines**

- Merge built-in snapshot, user deployments, and remote discovery with explicit
  precedence and provenance.
- Remove model-name substring routing and hard-coded Arena model checkboxes.
- Route by deployment/model capability, health, policy, price confidence, and
  routing owner.
- Add `llmswap deployments list|add|test` and
  `llmswap models list|refresh|show`; exact CLI naming requires a CLI review.
- Surface lifecycle, source, last verified date, unknown price, and deployment
  identity in SDK/CLI/Arena.

Exit gate: SDK, CLI, Best Answer, routing, diagnostics, pricing, and Arena read
the same catalog and produce the same target identity.

### Phase 6 — second expansion and native clouds

Effort: **10–18 engineer-days**, split into separate PRs
Change: **roughly 250–600 production lines and 350–800 test lines per genuinely
native protocol; presets are much smaller**

Candidate OpenAI-compatible presets: NVIDIA NIM, Cerebras, SambaNova,
DeepInfra, Nebius, and other services that pass the contract.

Native or special integrations: Amazon Bedrock, Azure OpenAI deployment/auth,
Google Vertex AI, Replicate jobs, Baseten deployments, and specialized
embeddings/image/audio/reranking protocols. Priority is set by customer demand
and the ability to maintain a live verification account, not by model-count
marketing.

Exit gate: a native integration has an owner, official source, conformance
fixtures, live verification route, and deprecation policy.

### Phase 7 — hardening and release readiness

Effort: **5–8 engineer-days**

- Full Python 3.9–3.13 and Linux/macOS/Windows matrix.
- Mandatory formatting, lint, security, unit, contract, integration, package,
  and migration gates; current core CI jobs must no longer use
  `continue-on-error` for provider-platform coverage.
- Clean-wheel install tests with minimal dependencies and selected extras.
- Performance and resource-leak tests for sync, async, streaming, cancellation,
  and repeated factory construction.
- Documentation, threat model, independent security review, and live smoke
  evidence for every `verified` provider.

Exit gate: an explicit owner release decision. This plan never publishes.

### Total expected scope

- Foundation through first expansion: **30–45 engineer-days**.
- Unified product surfaces and hardening: **12–20 additional engineer-days**.
- Production-grade first program total: **42–65 engineer-days**, roughly
  **9–13 weeks for one contributor** allowing for review and provider API
  surprises.
- Expected net change: **30–45 production/config/doc files**, approximately
  **4,500–7,500 production lines**, and **5,000–8,000 test/fixture lines**.
- Each later declarative preset: typically **0.5–1.5 days** after conformance.
- Each later native/special adapter: typically **3–7 days**, more for cloud IAM,
  regional endpoints, batch jobs, or multimodal streaming.

The plan deliberately pays the platform cost once. Continuing the current
class-per-provider pattern looks faster for one provider but makes every future
addition touch the same dozen product surfaces.

## Test strategy

### Test pyramid

```mermaid
flowchart TB
    L[Optional authorized live smoke tests] --> I[Surface and deployment integration tests]
    I --> C[Protocol and provider conformance tests]
    C --> U[Unit, schema, migration and security tests]
```

Live provider calls complement deterministic tests; they do not replace them.
Normal pull requests must not depend on paid credentials or network uptime.

### Shared protocol conformance cases

Every protocol adapter must be tested for:

- text chat and multi-turn roles;
- empty, null, multipart, and non-ASCII content;
- streaming chunk assembly, usage trailer, early close, malformed SSE, timeout,
  caller cancellation, and connection cleanup;
- zero, one, and multiple tool calls; invalid tool arguments; parallel tool
  calls; tool-result round trip;
- valid structured output, schema rejection, refusal, and bounded repair;
- usage present, absent, partial, and provider-specific;
- 400, 401/403, 404/model-not-found, 408, 409, 422, 429 with retry metadata,
  5xx, invalid JSON, HTML error body, and oversized body;
- secret-safe errors, logs, reprs, traces, and serialized diagnostics;
- exact sync/async normalized-result parity.

The deterministic test server must assert the outgoing method, URL, headers,
body, timeout, and redirect behavior, not only the returned text.

### Provider/deployment acceptance matrix

| Provider class | Deterministic acceptance test | Live acceptance test |
|---|---|---|
| Existing native providers | Golden request/response/error parity plus SDK-mocked tools/streaming where supported. | One minimal text request; tools/structured/streaming for every advertised capability. |
| OpenAI-compatible hosted preset | Exact base URL, auth header, model ID, parameter mapping, conformance suite, `/models` behavior. | List or explicitly address a model, then text + stream + advertised tools/schema. |
| OpenRouter | Attribution headers, concrete model route, upstream-routing mode, downstream identity parsing, no nested ambiguous retry. | Fixed model request and upstream-routed request; verify reported route evidence. |
| LiteLLM proxy | Customer URL, custom key reference, optional `/models`, fixed-vs-upstream routing ownership, safe failure behavior. | Run against a disposable local LiteLLM proxy with a fake backend, then optional real upstream. |
| DeepSeek, Z.AI/GLM, Kimi, Mistral | Provider preset contract plus documented incompatibility fixtures. | Current documented model: text, stream, tools/schema only when advertised. |
| Together, Fireworks, Hugging Face | Model IDs with vendor namespaces, discovery pagination/filtering, usage and error quirks. | One first-party/open-weight deployment per service and each advertised capability. |
| vLLM and SGLang | Loopback/private endpoint policy, model discovery, streaming cancellation, no-key and keyed modes. | Pinned container image/model fixture in an optional integration job. |
| LM Studio and llama.cpp | Loopback-only default, offline discovery, absent usage, malformed/partial stream handling. | Local smoke script with a documented small model; never required in hosted CI. |
| Ollama | Existing native API parity plus optional OpenAI-compatible mode comparison. | Local server, installed/missing model, chat, stream, cancellation. |
| Sarvam | Chat auth header and response plus independent translation request/response schema. | Minimal chat and translation smoke tests; no capability inferred from model naming. |
| Bedrock/Azure/Vertex | IAM/token mocking, region/project/deployment validation, retry/error normalization. | Dedicated least-privilege test account and one request per advertised capability/region class. |

### Per-target proof required

All targets must first pass the shared protocol tests. These are the additional
proofs that prevent a generic green test from hiding provider-specific failure:

| Target | Additional deterministic proof | Authorized live proof before `verified` |
|---|---|---|
| Anthropic | System/content-block translation, tool-use/tool-result blocks, refusal and token usage. | Text, stream, tool call, and structured-result flow on the documented default. |
| OpenAI | Chat-completions parameter rules, reasoning-model differences, tools, refusals, usage, and empty-content handling. | Text, stream, tool call, and schema flow on the documented default. |
| Gemini | Role/content conversion, safety response, function calls, multipart input, and token usage. | Text, stream/tool call where supported, plus one multimodal smoke before claiming vision. |
| Cohere | Native chat message conversion, billed-unit usage, auth/error normalization, and absent tools. | Minimal text request and every capability advertised in the catalog. |
| Perplexity | Fixed host, OpenAI-shaped request, search/citation metadata preservation, and model-not-found errors. | Current Sonar text request; verify any advertised search metadata. |
| IBM watsonx | Project ID, regional URL, SDK error mapping, parameter mapping, and missing usage. | Least-privilege project request in one documented region. |
| Groq | Model IDs containing `/`, tools, usage, rate-limit fields, and OpenAI-compatible fallback behavior. | Text, stream, and tool request on the documented default. |
| Ollama | Native tags/chat endpoints, missing model, no-key mode, loopback rule, usage, and cancellation. | Local text/stream using a documented small model. |
| xAI | Fixed host, both legacy/current env-key handling, reasoning/tool parameters, usage, and streaming. | Text, stream, and tool request on the documented default. |
| Sarvam | `api-subscription-key`, chat empty-content rejection, and independent translation payload/result. | One minimal chat and one minimal translation request. |
| LiteLLM proxy | Arbitrary approved base URL, custom key reference, `/models`, fixed/upstream routing mode, and downstream metadata. | Disposable local proxy with fake upstream; optional real upstream only with owner approval. |
| OpenRouter | Required/recommended attribution headers, provider-routing body fields, downstream identity, and routing-owner retry rule. | One fixed-model and one upstream-routed request with route evidence. |
| DeepSeek | Documented base URL/model IDs, reasoning content handling, tool/schema compatibility, and provider errors. | Current chat model text/stream; reasoning/tools only when claimed. |
| Z.AI / GLM | Current GLM model IDs, base URL, auth, reasoning/tool fields, and usage. | Current documented GLM text/stream and claimed tool/schema path. |
| Kimi | Current endpoint/auth, long model IDs, reasoning content, tools, and usage differences. | Current documented Kimi text/stream and each claimed capability. |
| Mistral | Endpoint/auth, model discovery, tool-call IDs, safe-prompt/provider fields, and usage. | Current general model text/stream/tool request. |
| Together | Namespaced model IDs, discovery, provider-specific request fields, usage, and rate limits. | One hosted open-weight model for text/stream and claimed tools/schema. |
| Fireworks | Account/model namespace, deployment/serverless ID, discovery, usage, and error body. | One serverless or dedicated model matching the documented preset. |
| Hugging Face Inference Providers | Provider-selection parameters, model/provider attribution, discovery limits, and routed error normalization. | One explicitly selected inference provider and model, with attribution checked. |
| vLLM | Custom model name, `/models`, no-key/key modes, extra-body controls, stream cancellation, and loopback/private trust. | Pinned container and small model in an optional integration job. |
| SGLang | Model discovery, server-specific sampling/tool fields, usage, streaming, and trust policy. | Pinned container and small model in an optional integration job. |
| LM Studio | Loopback-only default, no-key mode, offline/missing-model behavior, discovery, and absent/partial usage. | Local documented small-model text/stream script. |
| llama.cpp | Loopback-only default, configured model alias, grammar/schema fields, streaming, and absent/partial usage. | Pinned server build and small GGUF model in an optional job. |
| NVIDIA NIM | Catalog/model namespace, auth, OpenAI compatibility deviations, rate limits, and deployment URL policy. | One supported NIM endpoint/model and every claimed capability. |
| Cerebras | Current model IDs, rate-limit headers, stream behavior, usage, and unsupported fields. | Current documented text/stream model. |
| SambaNova | Current model IDs, auth/base URL, usage, stream termination, and error mapping. | Current documented text/stream model. |
| DeepInfra | Namespaced IDs, discovery, tools/schema behavior, usage, and provider-specific fields. | One current model for text/stream and claimed tools/schema. |
| Nebius | Namespaced IDs, auth/base URL, discovery, usage, and OpenAI compatibility deviations. | One current model for text/stream and claimed capabilities. |
| Amazon Bedrock | SigV4/IAM mocking, region/model access, Converse mapping, throttling, streaming events, and credential-chain safety. | Dedicated least-privilege account in one region; text and each claimed capability. |
| Azure OpenAI | Resource host allowlist, API version, deployment-vs-model identity, Entra/API-key auth, and content filters. | Dedicated test deployment using each supported auth mode selected for release. |
| Vertex AI | ADC/service-account safety, project/location/publisher identity, native errors, and stream/tool conversion. | Dedicated least-privilege project/location and each claimed capability. |
| Replicate | Prediction job lifecycle, polling/webhook states, cancellation, output variants, and timeout budget. | One cheap pinned-version prediction including cancellation handling. |
| Baseten | Customer deployment URL, auth, sync/async job shapes, schema variability, and private endpoint policy. | Dedicated test deployment with a pinned contract. |

### Catalog tests

- Schema rejects duplicate deployment aliases, malformed URLs, invalid lifecycle
  states, impossible limits, negative prices, and secrets stored as values.
- Merge precedence is deterministic: explicit request > user deployment/catalog
  > discovered model > built-in snapshot.
- A remote model with the same model family on two deployments remains two
  distinct targets.
- Offline discovery uses the last safe local snapshot and labels it stale; a
  corrupt or partially written refresh never replaces the prior catalog.
- Lifecycle migration warns for deprecated models, blocks retired defaults, and
  suggests a sourced replacement without rewriting explicit customer choices.
- Unknown prices remain unknown and are excluded from strict cost routing.
- Open-weight metadata records the specific license/source and never equates
  "open-weight" with unrestricted commercial or redistribution rights.

### Routing tests

- Required capabilities must be verified for the selected deployment/model;
  `unknown` is not eligible.
- Data policy, local/private constraints, allow/exclude lists, configured model
  overrides, health, cost confidence, and routing owner are deterministic.
- The route explanation identifies deployment, model, capability evidence,
  catalog source, and why alternatives were rejected without exposing secrets.
- A provider failure retries only within the configured attempt/time/cost
  budget. An ambiguous upstream-router failure does not cause an automatic
  cross-provider duplicate.
- Best Answer requires explicit approval before prompt data crosses deployment
  or provider trust boundaries.

### Security tests

- Reject credentials in URLs, unsupported schemes, control characters, unsafe
  path joining, and unapproved headers.
- Vendor presets cannot override their pinned host from environment variables.
- Custom public endpoints require HTTPS. Plain HTTP is allowed only for
  loopback; private/link-local destinations require explicit opt-in.
- Validate resolved destinations, disable redirects by default, revalidate any
  explicitly enabled redirect, and cover IPv4/IPv6, encoded hosts, DNS changes,
  proxy environment behavior, and localhost aliases.
- API keys are key references/environment values only; catalog and deployment
  files never serialize secret values.
- Logs, exceptions, telemetry, route evidence, test snapshots, and Arena API
  responses pass secret-canary tests.
- Bound response size, SSE line/chunk size, model-catalog size, connection count,
  timeouts, and retries to resist resource exhaustion.

### Compatibility and migration tests

- Load real-shaped v5.5, v5.6, v5.7, and v6rc config fixtures into schema v4.
- Preserve custom models, fallback order, cache/analytics choices, MCP security,
  and output permissions.
- Preserve `LLMClient(provider=..., model=..., api_key=...)`, current CLI global
  `--provider`, and direct imports for one deprecation cycle.
- Compare golden output shapes for `ask`, `chat`, `run`, `best`, `providers`,
  `doctor`, `compare`, Arena APIs, and Python sync/async clients.
- Test a wheel, not only an editable checkout, with base, `web`, and each native
  provider extra in clean virtual environments.

### Performance gates

- Shared adapter/factory overhead: p95 below 5 ms excluding network time.
- Streaming delivers the first received content chunk without full-response
  buffering.
- Repeated clients do not leak sessions, sockets, tasks, or threads.
- Catalog load is bounded and cached; refresh is atomic and does not block an
  active request path.

## Initial provider priorities

Priority is based on broad model reach, customer-owned deployment support,
protocol reuse, and maintenance feasibility—not on limiting LLMSwap to a user
segment.

| Priority | Scope | Reason |
|---|---|---|
| P0 | Common contracts, factory, secure transport, conformance suite | Prevents another generation of duplication. |
| P1 | LiteLLM, OpenRouter, DeepSeek, Z.AI/GLM, Kimi, Mistral | Immediate gateway and major model-family reach. |
| P1 | Together, Fireworks, Hugging Face Inference Providers | Broad hosted access to open-weight models. |
| P1 | vLLM, SGLang, LM Studio, llama.cpp | Customer-owned and local OpenAI-compatible inference. |
| P2 | NVIDIA NIM, Cerebras, SambaNova, DeepInfra, Nebius | More inference choices after the same contract passes. |
| P2 | Bedrock, Azure OpenAI, Vertex AI | High value but greater auth, region, and deployment complexity. |
| P3 | Replicate, Baseten, specialized modalities/endpoints | Job and modality semantics need purpose-built contracts. |

## Competitive position and interoperability

LiteLLM already exposes broad OpenAI-compatible SDK/proxy coverage, while
OpenRouter provides a hosted router across many providers. LLMSwap should
interoperate with both and focus its differentiation on local/BYOK use,
explainable policy-aware selection, safe cross-provider workflows, structured
results, MCP trust boundaries, and an SDK/CLI/Arena experience using one source
of truth.

The architecture should also leave room for an OpenAI-compatible LLMSwap server
in a later program. That server is not required for the provider expansion and
must not be built until the internal normalized contract and streaming behavior
are stable.

Current primary references for implementation validation:

- [LiteLLM documentation](https://docs.litellm.ai/)
- [OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection)
- [Z.AI API introduction](https://docs.z.ai/api-reference/introduction)
- [Together AI documentation](https://docs.together.ai/intro)
- [Fireworks AI concepts](https://docs.fireworks.ai/getting-started/concepts)
- [Kimi API overview](https://platform.kimi.ai/docs/api/overview)
- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/en/index)
- [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
- [SGLang documentation](https://docs.sglang.io/)
- [LM Studio REST API](https://lmstudio.ai/docs/developer/rest)
- [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

Official provider documentation must be checked again when each preset is
implemented; this list is planning evidence, not a permanent compatibility
claim.

## Decisions accepted for Phase 1

1. Accepted `deployment:model-id` as the canonical target while retaining
   current `provider:model` compatibility.
2. Accepted shared protocol codecs with separate sync/async transports, rather
   than wrapping async calls inside sync event loops.
3. Accepted `httpx` as the common OpenAI-compatible wire transport; native SDKs
   remain where they add real protocol/auth value.
4. Accepted the four-state support label and the rule that only authorized live
   evidence earns `verified`.
5. Accepted fail-closed capability routing and unknown-price handling.
6. Accepted endpoint trust modes and explicit private-network opt-in.
7. Accepted one routing owner per deployment for LiteLLM/OpenRouter.
8. No remotely maintained curated catalog yet. Phase 1 uses only packaged and
   user configuration; discovery remains disabled.

## Definition of done for the program

- One definition/canonical catalog drives SDK, CLI, routing, diagnostics,
  pricing, Best Answer, and Arena.
- Adding a normal OpenAI-compatible provider requires a preset, catalog entry,
  conformance fixtures, docs, and optional live evidence—not new client factory
  branches or duplicate sync/async classes.
- Existing ten-provider public behavior and configs have a documented migration
  and compatibility suite.
- Every advertised provider/model shows support level, capabilities, source,
  lifecycle, and last verified date.
- Custom endpoints are useful for public, loopback, and explicitly approved
  private deployments without weakening SSRF, credential, redirect, or logging
  protections.
- No provider is marketed as supported merely because its API resembles
  OpenAI's; it must pass the defined acceptance matrix.
- Release remains a separate explicit owner decision.
