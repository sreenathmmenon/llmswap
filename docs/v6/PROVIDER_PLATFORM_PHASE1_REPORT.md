# LLMSwap provider platform Phase 0–1 report

Status: **implemented and validated locally on `v6-development`**
Date: **2026-08-05**
Release state: **not pushed, tagged, published, or released**

## Outcome

Phase 0 froze the current ten-provider compatibility surface. Phase 1 added the
provider-platform value contracts, a single sync/async provider factory, a
secure HTTP transport foundation, and deployment-aware config schema v4.

No new provider is exposed or advertised. Anthropic, OpenAI, Gemini, Cohere,
Perplexity, IBM watsonx, Groq, Ollama, xAI, and Sarvam retain their existing
public names, defaults, direct class imports, and client constructor shapes.

## Accepted architecture decisions

- Canonical future targets use `deployment:model-id` and split only on the
  first colon; current `provider:model` targets remain compatible.
- Protocol codecs will be shared while sync and async transports remain native.
- `httpx` is the common HTTP transport foundation.
- Support levels are `verified`, `compatible`, `experimental`, and
  `deprecated`; only authorized live evidence can produce `verified`.
- Required unknown capabilities fail closed; unknown price is not zero.
- Custom endpoint trust is explicit and private-network access is opt-in.
- LiteLLM/OpenRouter deployments will declare one routing owner.
- No remotely maintained catalog is enabled in this phase.

## Files changed

### Compatibility baselines

- `tests/provider_platform/fixtures/config_v3.yaml`
- `tests/provider_platform/fixtures/provider_registry_v6rc1.json`
- `tests/provider_platform/test_public_compatibility.py`
- `tests/provider_platform/test_targets_and_routing.py`
- `tests/provider_platform/test_cli_and_arena_contracts.py`

These tests freeze registry metadata, direct provider imports/signatures,
sync/async client constructors, config v3 behavior, target parsing, routing
profiles and evidence, CLI commands/provider choices, provider JSON, and the
Arena models envelope.

### Typed platform contracts

- `llmswap/provider_platform/__init__.py`
- `llmswap/provider_platform/contracts.py`
- `llmswap/provider_platform/definitions.py`
- `tests/provider_platform/test_contracts.py`
- `tests/provider_platform/test_definitions.py`

The immutable contracts separate provider definitions, deployments, model
families, deployed models, capability evidence, price evidence, normalized
requests/responses/errors, and stream events. Model IDs remain opaque.
Diagnostic and provider-extension mappings are deeply frozen and scrub likely
credential keys before retention.

### Shared construction and transport

- `llmswap/provider_platform/factory.py`
- `llmswap/provider_platform/transport.py`
- `llmswap/client.py`
- `llmswap/async_client.py`
- `tests/provider_platform/test_factory.py`
- `tests/provider_platform/test_client_factory_integration.py`
- `tests/provider_platform/test_transport_security.py`

Both clients now delegate to one registry-driven factory. Their duplicated
provider-specific construction branches were removed. Existing adapter classes
remain unchanged and directly importable.

The transport foundation rejects URL credentials, query/fragment base URLs,
invalid schemes/ports, traversal, unsafe address classes, unapproved private
destinations, non-loopback HTTP, redirects, oversized responses, inherited
proxy settings by default, and secret-bearing displayed errors. It has distinct
sync and async clients and bounded connection/timeout settings.

### Config schema v4

- `llmswap/config.py`
- `tests/test_config_migration.py`
- `tests/provider_platform/test_config_v4.py`
- `tests/provider_platform/fixtures/config_v55.yaml`
- `tests/provider_platform/fixtures/config_v56.yaml`
- `tests/provider_platform/fixtures/config_v57.yaml`
- `tests/provider_platform/fixtures/config_v6rc.yaml`

Schema v4 preserves the existing `provider` subtree and explicit model choices.
It adds built-in deployment aliases and disabled-by-default catalog discovery.
Deployment records are validated through the typed `Deployment` contract and
store environment-variable names—not key values. Migration/import/set/unset are
validated before replacing usable in-memory state, and pre-migration bytes are
kept once in `.pre-v4.bak`.

## Validation evidence

| Check | Result |
|---|---|
| Full tests | **264 passed, 7 skipped** |
| Coverage | **45.87%**, above the enforced 32% baseline |
| Provider-platform focused tests | **117 passed** |
| Full Black check | **88 files unchanged; pass** |
| Provider-platform Ruff | **pass** |
| Provider-platform + config mypy | **pass** |
| Compileall | **pass** |
| Bandit medium/high | **no findings** |
| `pip-audit --local` | **no known vulnerabilities**; editable LLMSwap itself is not a PyPI dependency |
| sdist and wheel build | **pass** |
| Twine metadata check | **pass** |
| Wheel contents check | **pass** |
| Clean wheel install/import | **pass on Python 3.9.6** with installed dependencies |
| Diff whitespace check | **pass** |

No test read `~/.env`, called a paid provider, required network provider uptime,
or retained a real API key.

## Compatibility evidence

- Registry order/defaults/capabilities and provider class names match the
  captured v6rc1 fixture.
- Direct sync/async provider class imports and constructor signatures remain.
- `LLMClient` and `AsyncLLMClient` constructor signatures remain unchanged.
- Existing CLI commands and global provider choices remain unchanged.
- Existing routing profiles and route-result shape remain unchanged.
- Existing Best Answer target parsing remains unchanged.
- The Arena `/api/models` envelope and built-in model record shape remain.
- Real-shaped v5.5, v5.6, v5.7, and v6rc configurations migrate while
  preserving customer model, fallback, cache, analytics, MCP, and output
  choices.

## Known remaining risks

- The new HTTP transport is not used by a public provider yet. DNS destinations
  are checked by default before each request, but Phase 2 must close the
  resolver-to-connect time-of-check/time-of-use gap before customer-supplied
  endpoints are exposed.
- Provider request/response logic remains duplicated in current sync and async
  adapters. Phase 2 adds the common OpenAI-compatible codec; Phase 3 migrates
  existing adapters only after conformance parity.
- Routing, pricing, verification, diagnostics, and Arena still read legacy
  provider/catalog structures by design; unification is Phase 5.
- The repository-wide Ruff baseline currently reports 905 legacy findings.
  The new provider-platform package is clean. No lint rule or coverage gate was
  weakened.
- Mypy passes for the new provider platform and config, while the legacy
  `llmswap/client.py` surface retains 13 pre-existing type findings.
- The hosted Python 3.9–3.13, Linux/macOS/Windows matrix has not run for this
  local branch. The built wheel was installed and imported on local Python
  3.9.6.
- No live provider validation was performed because Phase 0–1 exposes no new
  provider behavior.

## Phase 2 authorization prompt — completed locally

The owner subsequently authorized this prompt. Its implementation and evidence
are recorded in
[`PROVIDER_PLATFORM_PHASE2_REPORT.md`](PROVIDER_PLATFORM_PHASE2_REPORT.md).

```text
Implement Phase 2 only from docs/v6/PROVIDER_PLATFORM_PLAN.md, starting from
the accepted Phase 0–1 commits. Do not add or advertise a new provider, migrate
an existing provider, release, tag, publish, or push.

Build one OpenAI-compatible protocol adapter on the accepted normalized
contracts and secure sync/async HTTP transports. Implement chat, streaming,
tool calls, structured-output request mapping, usage, finish reasons,
provider-namespaced fields, cancellation, timeouts, and normalized safe errors.
Add a deterministic local HTTP/SSE conformance server covering the complete
Phase 2 matrix. Assert exact outgoing method, approved URL, headers, body,
timeouts, redirect policy, response limits, cleanup, and sync/async parity.

Before exposing custom endpoints, eliminate or explicitly contain DNS
resolution/connect TOCTOU and prove it with IPv4/IPv6, redirect, proxy,
private/link-local, DNS-change, and secret-canary tests. `/v1/models` discovery
must remain optional and cannot run merely by loading configuration.

Keep current provider classes, clients, registry, CLI, routing, Best Answer,
and Arena behavior compatible. Stop after Phase 2 and provide full deterministic
test, security, type/lint, package, and clean-wheel evidence for owner review.
```
