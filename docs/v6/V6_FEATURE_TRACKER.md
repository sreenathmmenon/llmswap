# LLMSwap v6 feature tracker

Status: **unreleased development work on `v6-development`**  
Tracking baseline: **`71ae21d` on 2026-08-06**  
Release actions: **not authorized** — do not tag, publish, push, or release from
this document.

This is the durable inventory of product, architecture, security, compatibility,
and validation work added for LLMSwap v6. It is intentionally separate from the
changelog: the changelog is customer-facing release communication, while this
file records implementation evidence and incomplete work so it is not lost.

## 2026-08-08 final security and release-candidate closure

Status: **code-level GO for the v6 release candidate; intentionally unreleased.**
No commit, tag, push, or package publication was performed.

The final owner-level remediation closed the original postmortem blockers and
the follow-up adversarial findings:

- Provider failures are category-opaque across sync and async paths. Raw
  response bodies, prompts, credentials, headers, exception properties,
  causes, and contexts are not reachable from public LLMSwap errors.
- MCP remote transports fail closed for unsafe destinations and rebinding,
  enforce monotonic end-to-end deadlines and cumulative header/body/event
  limits, bound connection-pool churn, and clean up stdio process groups,
  including descendants.
- MCP registration, replacement, duplicate-name races, cancellation, close,
  health checks, and rejected-provider discovery have explicit ownership and
  deterministic loser cleanup.
- Explicit MCP requests never silently downgrade to ordinary chat. Execution
  Guard validates immutable calls, requires approval by default, enforces
  replay/capacity/result/deadline bounds, and has equivalent native async
  behavior.
- Arena requires its launch token, validates Host and Origin, remains
  loopback-only, rejects debug serving and oversized requests, and applies
  bounded provider concurrency and request deadlines.
- Provider and Best Answer work use caller-visible total deadlines with bounded
  abandoned-work capacity. Normalized content uses documented aggregate bounds
  rather than the obsolete 4,096-character cap.
- Analytics validates strict finite bounded input and commits the usage event,
  daily aggregate, and monthly budget update in one `BEGIN IMMEDIATE`
  transaction. Concurrent updates and injected failures prove consistency and
  rollback.
- `LLMClient.chat()` now implements the advertised provider/model/messages/
  tools/options-aware cache contract, including TTL, bypass, immutable cached
  values, and exclusion of conversation/tool calls where reuse is unsafe.
- CLI teaching, analytics export, costs, lifecycle, backward-compatibility, and
  MCP entry-point contracts are executable. Every advertised subcommand and
  `llmswap-mcp --help` succeeds.
- Shipped customer examples execute against fake provider contracts, return
  nonzero on failure, close owned resources, write outputs atomically at
  `0700/0600` on POSIX, and do not leak unexpected provider errors. The PDF
  agent uses provider-neutral tool-result formatting plus Execution Guard and
  explicit per-call approval.
- Private storage now fails closed when POSIX permissions cannot be enforced;
  it does not publish a temporary output after a permission failure.
- Declared minimum provider SDKs have executable construction/signature gates,
  including a separate Python 3.10 IBM watsonx floor. Package-wide MyPy and
  import sorting are blocking CI checks; formatting covers package, tests,
  examples, and the enterprise evaluator.

Final exact-worktree evidence:

- **838 tests passed; 70.66% aggregate coverage** (60% gate passed);
- selected blocking Ruff, Black, isort, package-wide MyPy, Bandit medium/high,
  pip-audit, compileall, and `git diff --check`: pass;
- all five workflow YAML files parse and every GitHub Action reference is
  commit-pinned;
- fresh wheel and sdist: build, Twine, wheel-content inspection, secret/cache/
  bytecode inspection, isolated install, import, `pip check`, main CLI, and MCP
  CLI smoke: pass;
- live low-cost smoke from the allowlisted `~/.env`: OpenAI `gpt-5.6` pass;
  Sarvam `sarvam-105b` pass; Gemini reached the real service but the locally
  supplied credential was rejected as authentication. No credential value was
  logged, and this external credential state does not invalidate deterministic
  Gemini SDK-floor, adapter, error-mapping, or lifecycle tests.

Remaining release operations are deliberately external gates: run the hosted
Linux/macOS/Windows Python 3.9–3.13 matrix and replace/activate the Gemini
credential if live Gemini evidence is required. These are not open code
blockers and do not authorize a release.

## 2026-08-07 blocker-remediation checkpoint

Status: **all 12 original code-level P0 findings and all seven follow-up
independent-audit findings are locally remediated; v6 remains unreleased.**
This is not authorization to tag, push, publish, or release.

- Cache fingerprints now isolate provider, model, request kind, tools, policy
  inputs, and options; cached values are deep-copy isolated and deeply sized.
- Workspace learning has no network egress by default and requires explicit
  provider/model opt-in; sync and async workspace accounting is implemented.
- Arena uses one immutable provider/model client per worker, closes every owned
  client, bounds request/body/prompt/model/concurrency inputs, and refuses
  non-loopback or debug serving.
- Arena streaming is honestly result-level SSE; the unsupported sync token
  streaming example was replaced by an async provider-specific example.
- Arena has a self-contained, nonce-CSP UI and renders provider output only as
  text; remote CDN dependencies and executable model HTML are removed.
- The PDF calculator uses a bounded arithmetic AST, never `eval`.
- Project/home dotenv loading is source-aware and allowlisted; exported values
  retain precedence and project files cannot import proxies, base URLs,
  editors, or browsers.
- Runtime, Best Answer, Arena, verification, provider probes, MCP CLI, and
  provider transports now have tested cleanup paths; client close is idempotent.
- Model catalog merging is immutable and idempotent; ambiguous IDs fail closed
  and provider:model identity is preserved.
- Sync Execution Guard enforces its own deadline even if a backend ignores the
  timeout; MCP pools reject double/foreign release and scale before waiting.
- Shipped schemas reject unsupported or unbounded contracts before provider
  calls; retry settings fail before routing/client construction.
- Release gates compile and security-scan shipped examples, run strengthened
  correctness lint, generate the advertised JUnit artifact, and smoke-test the
  installed wheel. The stale evaluation report, tracked `.test-venv`, stale
  MANIFEST, and unsupported `Typing :: Typed` claim were removed.
- Python 3.9 annotation imports are compatible and were exercised with an
  actual 3.9 interpreter, matching the declared support floor.
- MCP pool shutdown owns connections temporarily held by health checks, closes
  them without resurrection, and never waits indefinitely for a blocked
  health probe.
- Structured output rejects non-standard `NaN` and infinity values during both
  parsing and numeric schema validation.
- Every shipped example uses the source-aware environment allowlist; direct
  `load_dotenv` bypasses are forbidden by regression test.
- Sync Sarvam calls have a caller-visible total deadline, bounded streamed
  bodies, body-inclusive latency, and reliable response closure.
- Timed-out provider verification cannot accumulate without bound; unfinished
  SDK work holds one of a fixed number of process-wide slots until cleanup.
- Tag builds delete prior artifacts, validate wheel and sdist contents, reject
  unsafe example markers, and smoke-test an installed wheel from outside the
  source checkout. Stale local `dist/` archives were deleted.

Additional correctness repairs completed in the same pass include weighted
analytics aggregation, unknown-price handling, async provider usage parity,
Sarvam timeout/response bounds and optional reasoning fields, bounded provider
verification, safe logger ownership, workspace cross-process file locking, and
bounded SSE connection waits.

Local evidence from this checkpoint:

- full suite: **685 passed**, **66.84% aggregate coverage** (32% gate passed);
- focused security scan: Bandit medium/high, package + shipped examples: pass;
- dependency audit: no known vulnerabilities in the installed dependency set;
- Black, strengthened Ruff correctness gate, compileall, and `git diff --check`:
  pass;
- wheel and sdist build: pass; Twine and wheel-content checks: pass;
- fresh Python 3.9 wheel and sdist installations outside the checkout:
  `import llmswap`, `llmswap --version`, `llmswap-mcp --help`, and
  `python -m llmswap --version`: pass.

Still required before any release decision: the configured OS/Python CI matrix,
controlled live smoke evidence for every provider claimed as live-supported,
and final executable documentation/link review. These are validation gates, not
unfixed versions of the 12 code blockers.

## Status vocabulary

- **Implemented**: present on `v6-development` with deterministic local tests.
- **Migrated**: an existing public path now uses the new platform while retaining
  its compatibility contract.
- **In progress**: approved for v6 but not yet complete or release-ready.
- **Deferred**: intentionally outside the current v6 implementation scope.
- **Blocked**: required before release and awaiting evidence or a decision.

## 1. Cohesive v6 runtime and product surface

Status: **Implemented** in `2040882`.

### High-level sync and async runtime

- Added `LLMSwap` and `AsyncLLMSwap` as the recommended policy-aware APIs while
  retaining `LLMClient` and `AsyncLLMClient` for explicit provider control.
- Added `LLMSwap.run()` / `AsyncLLMSwap.run()` with a shared `RunResult`
  contract containing content, provider/model, route evidence, policy evidence,
  attempts, fallback history, usage, and optional structured data.
- Added the `llmswap run` CLI without removing the v5 CLI commands.

Primary implementation: `llmswap/runtime.py`, `llmswap/app.py`,
`llmswap/__init__.py`.

### Deterministic capability routing

- Added profiles for balanced quality, maximum quality, speed, cost,
  private/local execution, and research.
- Added provider allow/deny constraints and capability-aware eligibility.
- Added ranked routes, bounded provider fallback, and deterministic route
  evidence that does not retain prompt content or credentials.
- Added dry-run route inspection and explain-route output.
- Unknown required capabilities fail closed; unknown price is not treated as
  zero.

Primary implementation: `llmswap/routing.py`, `llmswap/runtime.py`.

### Portable structured output

- Added JSON Schema parsing and validation independent of provider-specific
  structured-output features.
- Added bounded repair attempts and a structured result containing the parsed
  data, final response, validation attempts, and errors.
- Added equivalent sync and async helpers.

Primary implementation: `llmswap/structured.py`.

### Outbound data policy

- Added `balanced`, `strict`, `redact`, and explicit `off` modes.
- Added credential and personal-identifier detection before provider egress.
- Findings retain categories and offsets, not matched sensitive values.
- Added block, warn, and redact outcomes with non-sensitive policy evidence.
- Applied the policy to the v6 runtime, Arena comparison/Best Answer requests,
  MCP CLI prompts, and MCP results returned to an LLM.

Primary implementation: `llmswap/security.py`, `llmswap/runtime.py`,
`llmswap/web/app.py`, `llmswap/cli/mcp_cli.py`.

### Arena policy controls

- Added outbound data-policy selection to Arena comparison and Best Answer.
- Removed wildcard browser CORS from the local Arena.
- Preserved the existing `/api/models` envelope and built-in model record
  shape under compatibility tests.

Primary implementation: `llmswap/web/app.py`,
`llmswap/web/templates/index.html`.

## 2. MCP and tool safety

### v6 execution boundary

Status: **Implemented baseline** in `2040882`; **native Execution Guard locally
validated in the current uncommitted working tree** as of 2026-08-06.

- Removed duplicate implicit MCP execution from `LLMClient.chat()`.
- Model tool requests are exposed as proposals; execution is a separate call.
- Added explicit approval and JSON Schema argument validation before the
  high-level MCP execution path.
- Added per-call interactive approval in the MCP CLI, non-interactive default
  denial, and an explicitly unsafe `--yes` session override.
- Added duplicate-tool protection by namespacing later collisions.
- Disabled direct execution of model-generated shell commands.

`approved=True` remains a one-call compatibility path, not a reusable grant. It
is evaluated only after the exact invocation is snapshotted, schema-validated,
and checked against hard policy denials. New applications can use the inline
approval callback to inspect the immutable invocation immediately before its
single dispatch.

### MCP transport hardening

Status: **Implemented baseline** in `2040882`; **hostile transport bounds and
deterministic conformance added in the current uncommitted working tree**.

- Local stdio MCP subprocesses receive a minimal environment and do not inherit
  provider credentials or unrelated parent-process secrets by default.
- Remote MCP URLs require HTTPS except for loopback development.
- URL userinfo/query/fragment credentials, unsafe literal/DNS-resolved
  destinations, unapproved private networks, and redirects across the trust
  boundary are rejected; remote URLs are excluded from info logs.
- Added bounded stdio frames/queues, legacy HTTP response bodies, and SSE
  events/queues with cumulative byte accounting and terminal cleanup on
  overflow.
- Added compact UTF-8 outbound messages, strict JSON-RPC response envelopes,
  and one monotonic deadline across serialization, send, interleaved
  notifications, and receive.
- Added serialized request/response access, strict negotiated protocol
  validation, and byte/count/cursor-bounded paginated `tools/list` discovery
  with linear-time collision handling.
- Added real-subprocess stdio, loopback legacy HTTP, and hostile transport
  fixtures covering lifecycle, calls, notifications, errors, overflow, and
  deadline floods.
- Local stdio remains the verified MCP path; the legacy remote URL transport is
  still experimental and is not modern Streamable HTTP.

### Execution Guard

Status: **Implemented and locally validated for synchronous and native
asynchronous MCP execution as of 2026-08-06**.

Approved scope:

- immutable, provider-neutral tool-call proposals;
- deterministic allow/deny/require-approval policy decisions;
- inline approval against the exact immutable call, arguments, call ID,
  source/server, definition digest, and fingerprint, with atomic one-use replay
  protection before backend dispatch;
- complete MCP input-schema preservation and validation;
- bounded schema preflight and a deliberate absent/2020-12/2019-09/Draft 7
  subset; rejection of external/cyclic references, regex, `uniqueItems: true`,
  conditional/dependency/unevaluated keywords, and excessive
  branch/collection/instance/work plans before validator construction;
- MCP annotation preservation as non-authoritative hints; automatic allow rules
  require canonical `server:remote_tool` identities and aliases are deny-only;
- secret-safe lifecycle events for proposed, validated/invalid, policy
  evaluated, approval requested, approved/denied, started, succeeded, failed,
  cancelled, and rejected results;
- argument/result redaction in default diagnostics;
- MCP CLI attempt and round budgets plus guard-level argument, timeout, result,
  and replay-ledger limits;
- stale-definition, malformed result, declared output-schema, and
  server-reported-error rejection;
- complete schema transmission through OpenAI-, Anthropic-, and Gemini-style
  provider tool formats;
- deterministic aliases for duplicate/invalid remote tool names, bounded/log-safe
  identities, keyed event digests, per-tool malformed-definition isolation, and
  full connection cleanup;
- native async MCP client registration, official SDK 2.x-shaped models,
  immutable and cumulatively bounded discovery, awaited approval and dispatch,
  timeout cancellation, target rechecks, result validation, and owned-resource
  cleanup when the supplied client exposes a close method.

Not claimed in this v6 implementation: reusable signed grants, principals,
persistent workflow state, cross-process replay state, concurrency scheduling,
or a general application-tool registry. Those require separate contracts and
tests.

Security principle: a static multi-step LLM-generated plan is not an execution
authority. LLMSwap will authorize each concrete model-proposed call immediately
before dispatch because subsequent calls can change after every tool result.

External Issue #10 and its linked prototypes are design inputs only. IAMY is
not vendored or copied. The OpenClaw implementation is Apache-2.0 and
experimental; any future source-level reuse would require explicit provenance,
license/notice compliance, attribution, and a separate review.

## 3. Local data, logging, and state safety

Status: **Implemented** in `2040882`.

- Added shared private filesystem helpers for LLMSwap-owned directories and
  atomic state replacement.
- New configuration, logs, model settings, workspace state, and generated files
  use user-only permissions where supported.
- Added migration of generated-output permissions from `0644` to `0600`.
- Added secret-safe error and metadata logging that avoids retaining provider
  bodies, headers, credentials, prompts, and tool results by default.
- Provider status and verification discover project `.env` and `~/.env`
  consistently without overriding exported environment variables.
- Gemini credential resolution now accepts `GOOGLE_API_KEY` and
  `GEMINI_API_KEY` everywhere, follows the Google SDK's precedence, and reports
  rejected credentials with the provider's actual status without exposing
  either value.
- Fixed concurrent provider verification initialization and retained
  secret-safe diagnostics.

Primary implementation: `llmswap/private_storage.py`, `llmswap/security.py`,
`llmswap/logging_handler.py`, `llmswap/config.py`, `llmswap/verification.py`.

## 4. Provider-platform foundation

### Compatibility freeze

Status: **Implemented** in `91a9d49`.

- Added golden fixtures for registry/config state and tests for public provider
  imports, constructor signatures, routing targets, CLI choices, provider JSON,
  Best Answer target parsing, and the Arena model envelope.
- Froze the existing ten-provider public surface: Anthropic, OpenAI, Gemini,
  Cohere, Perplexity, IBM watsonx, Groq, Ollama, xAI, and Sarvam.

### Typed normalized contracts

Status: **Implemented** in `e511fc1`.

- Added immutable contracts for provider definitions, deployments, model
  families, deployed models, capabilities/evidence, pricing/evidence,
  normalized messages, tool calls, requests, responses, errors, and stream
  events.
- Model IDs remain opaque and canonical deployment targets split only on the
  first colon.
- Diagnostic and provider-extension mappings are deeply frozen and scrub
  likely credential fields before retention.

Primary implementation: `llmswap/provider_platform/contracts.py`,
`llmswap/provider_platform/definitions.py`.

### Shared provider construction

Status: **Implemented** in `e511fc1`.

- Replaced duplicate sync/async client construction branches with one
  registry-driven factory.
- Retained existing direct provider imports and client constructor signatures.

Primary implementation: `llmswap/provider_platform/factory.py`,
`llmswap/client.py`, `llmswap/async_client.py`.

### Deployment-aware config schema v4

Status: **Implemented** in `5942049`.

- Preserves the existing provider subtree, fallback/cache/analytics/MCP/output
  settings, explicit model choices, and local/custom selections.
- Adds validated deployment aliases and disabled-by-default catalog discovery.
- Stores credential environment-variable references, never key values.
- Validates import/set/unset/migration before replacing usable in-memory state.
- Preserves pre-migration bytes once in a `.pre-v4.bak` file.
- Adds real-shaped migration fixtures for v5.5, v5.6, v5.7, and v6rc.

Primary implementation: `llmswap/config.py`.

## 5. Secure common provider transport and protocol adapter

### Bounded sync/async HTTP and SSE transport

Status: **Implemented** in `29295fa`.

- Added separate native sync and async HTTP clients with bounded connection,
  timeout, buffered-body, stream-byte, chunk, and SSE-line limits.
- Rejects credentials/query/fragment in base URLs, invalid schemes and ports,
  traversal, unsafe address classes, non-loopback HTTP, redirects, inherited
  proxies, compressed responses, and secret-bearing displayed errors.
- Resolves and validates DNS under a bounded worker budget, pins a validated
  literal address through connect, and preserves Host/TLS SNI.
- Deterministically closes responses on success, early exit, error, timeout, and
  cancellation; paid POST requests are not automatically retried.

Primary implementation: `llmswap/provider_platform/transport.py`.

### Deterministic OpenAI-protocol conformance server

Status: **Implemented** in `e6ea585`.

- Added an isolated loopback HTTP/SSE server that reads no provider credentials
  and makes no public network requests.
- Covers text, Unicode, usage variants, structured output/refusal, tools,
  parallel calls, stream events, malformed/early streams, delays, response
  bounds, request IDs, status families, and secret canaries.

Primary implementation: `tests/provider_platform/conformance/`.

### Normalized OpenAI-compatible adapter

Status: **Implemented internally** in `86d0dac`, hardened by `48c18f6` and
`e11e152`.

- Adds sync/async chat completions and streaming over the normalized contracts.
- Supports system/user/assistant/tool messages, URL-referenced multipart media,
  opaque model IDs, single/multiple/parallel tool calls with opaque argument
  text, JSON Schema request mapping, refusals, partial usage, finish reasons,
  provider-namespaced fields, model discovery, cancellation, and safe errors.
- Rejects extension collisions and credential-bearing headers/fields.
- Model discovery is explicit and never runs during configuration loading or
  adapter construction.

Primary implementation:
`llmswap/provider_platform/adapters/openai_compatible.py`.

## 6. Existing-provider migration onto the platform

### SDK-shaped compatibility facade

Status: **Implemented** in `cb08615`.

- Provides the narrow `client.chat.completions.create(...)` shape used by
  existing OpenAI-shaped LLMSwap provider classes.
- Preserves supported message roles, nullable content, legacy function fields,
  tool/result history, multipart images, sampling fields, usage, finish reasons,
  `model_dump()`, and `to_dict()` compatibility.
- Uses lazy reusable transport pools and deterministic sync/async closure.

Primary implementation: `llmswap/provider_platform/compatibility.py`.

### Perplexity migration

Status: **Migrated** in `cb08615`.

- Replaced the custom OpenAI SDK base URL with an immutable built-in preset over
  the normalized adapter and secure pooled transport.
- Preserved constructor/API-key behavior, provider/model identity, request
  defaults, usage fallback, response shape, and public imports.
- Safely retains allowlisted citations and search results in metadata.
- Does not enable model discovery.

### xAI migration

Status: **Migrated** in `cb08615`.

- Replaced the custom OpenAI SDK base URL with an immutable built-in preset.
- Preserved sync and async key precedence, request limits, timeouts, text/chat/
  tool/stream behavior, usage, finish reasons, nullable content, and imports.
- Tool metadata retains a sanitized SDK-shaped compatibility response rather
  than a raw provider body.

### Providers intentionally retained on native SDKs

- **OpenAI**: native completion-token, reasoning, tool, and SDK response behavior.
- **Groq**: common-adapter protocol parity evaluated, but native SDK retained
  pending deeper rate-limit/error/stream and direct-client compatibility work.
- **Sarvam**: native chat and translation semantics retained; translation needs
  a future explicit normalized capability before removing the legacy branch.
- Other existing providers remain on their current adapters until separately
  evaluated and authorized.

No provider was added, removed, renamed, newly advertised, or marked verified by
the provider-platform phases.

## 7. Compatibility guarantees currently under test

- Existing ten provider names, defaults, registry ordering, direct class
  imports, and public constructor signatures remain available.
- `LLMClient` and `AsyncLLMClient` constructor signatures remain unchanged.
- Existing CLI commands and global provider choices remain unchanged.
- v5 routing profiles, Best Answer target syntax, MCP entry points, provider
  status JSON, and Arena model envelope remain compatible.
- Real-shaped v5.5/v5.6/v5.7/v6rc configuration migrations preserve customer
  model, fallback, cache, analytics, MCP, and output choices.
- Provider errors remain in the documented legacy exception families while
  excluding raw response bodies, credentials, and sensitive exception chains.

## 8. Validation evidence captured so far

Committed rows are historical snapshots at the corresponding accepted commit.
The final row records the current uncommitted working tree and must be rerun
after any further code change.

| Baseline | Full tests | Coverage | Focused evidence |
|---|---:|---:|---|
| v6 runtime/security `2040882` | 147 passed, 7 skipped | 37.51% | Bandit and dependency audit clean; wheel build/install passed |
| provider platform Phase 0–1 `5942049` | 264 passed, 7 skipped | 45.87% | 117 platform tests; lint/type/package/security gates passed |
| provider platform Phase 2 `e11e152` | 366 passed, 7 skipped | 50.12% | 123 adapter/transport tests; all documented gates passed |
| provider platform Phase 3 `71ae21d` | 410 passed, 7 skipped | 53.51% | 34 migration and 263 platform tests; all documented gates passed |
| Final v6 hardening working tree (uncommitted, 2026-08-06) | 614 passed, 7 skipped | 61.05% | Sync/async guard, stdio/HTTP/SSE conformance, critical Ruff, Black, focused MyPy, compile, Bandit, dependency audit, package metadata, wheel contents, clean Python 3.11 wheel install, official MCP SDK 2.0 models, and pinned filesystem MCP passed |
| Gemini credential repair (uncommitted, 2026-08-07) | 626 passed, 7 skipped | 61.41% | Both official environment aliases, SDK-compatible precedence, CLI/home dotenv discovery, provider factory, routing, status, live verification, HTTP status preservation, secret-safe diagnostics, critical Ruff, Black, compile, and Bandit passed |

Current security evidence: `pip-audit` found no known dependency
vulnerabilities (the local unreleased `llmswap` package itself is not on PyPI),
and Bandit reported zero medium/high findings. Its 14 low findings are existing
defensive catches, explicit subprocess boundaries, two false-positive boolean
field names, and existing transport assertions; none is a medium/high release
finding. The pinned filesystem MCP package's production dependency tree also
reported zero npm audit advisories, although npm emits a deprecation warning for
its current `glob@10.5.0` dependency.

Provider-platform deterministic tests used mocks or loopback conformance
servers. Separate bounded live checks used configured credentials without
fallback: OpenAI and Sarvam passed. Gemini discovery and request construction
now pass, but Google's live API rejects the credential currently stored in
`~/.env` with `API_KEY_INVALID` (HTTP 400); no key value was logged. The
pinned filesystem MCP server was exercised without an LLM/provider call and
accepted all 14 advertised tool definitions plus one governed read.

## 9. Known blockers and unfinished work

### Required before any v6 release

- Run the hosted Python/OS CI matrix with security jobs mandatory.
- Complete authorized live smoke tests for every supported configured default;
  rotate the externally managed Gemini credential rejected by Google and do not
  infer verification through fallback.
- Verify production GitHub environment protection and trusted-publishing
  settings outside the repository.

Completed release-gate evidence through 2026-08-07: independent Execution Guard and
threat-model review; official-source audit of all ten default model IDs;
v5.5/v5.6/v5.7/v6rc migration fixtures; native async execution parity;
real pinned filesystem stdio and loopback legacy HTTP conformance; adversarial
schema/replay/transport tests; and blocking local CI/security workflow gates.
The final adversarial review reports no unresolved Critical/High finding. The
final dependency/static audits, 626-test coverage run, sdist/wheel metadata and
contents checks, clean Python 3.11 wheel import, official MCP SDK 2.0-shaped
guarded call, and pinned filesystem MCP guarded read all pass locally.

### Resolved during Execution Guard implementation

- Updated the customer MCP account-agent example to use the public approved
  execution API.
- Preserved complete input/output schemas, annotations, and metadata during MCP
  discovery and provider transmission.
- Stopped `LLMClient.chat()` from mutating caller-owned tool lists.
- Made server-level discovery failures explicit and isolated malformed tools
  with type-only diagnostics.
- Made `LLMClient.close()` close every registered MCP server.
- Added explicit MCP CLI tool-call and tool-round terminal limits.

### Remaining concrete limitations

- Remote URL MCP remains a legacy request/response/SSE compatibility path, not
  modern Streamable HTTP.
- `tools/list_changed` is observed during traffic but there is no background
  dispatcher, so idle clients do not receive immediate invalidation callbacks.
- The replay ledger is per client process; server-side idempotency and durable
  cross-process workflow authorization remain application responsibilities.

## 10. Deliberately deferred beyond the current v6 scope

- Hosted gateway, hosted key vault, or remotely managed default catalog.
- Unbounded autonomous tool execution.
- Treating model agreement or schema validity as factual correctness.
- Silent model/provider choice without deterministic routing evidence.
- Wholesale provider expansion before existing adapters and contracts are
  hardened.
- Groq cutover, Sarvam native translation normalization, and remaining provider
  migrations without separate parity evidence and authorization.
- Experimental MCP 2026 protocol features until the supported revision and
  compatibility strategy are explicitly selected.
- Release tag, PyPI/TestPyPI upload, Homebrew update, website launch, or public
  announcement without an explicit owner decision.

## 11. Evidence map

- Product plan and release gates: `docs/v6/PLAN.md`
- Provider-platform architecture and phased roadmap:
  `docs/v6/PROVIDER_PLATFORM_PLAN.md`
- Phase 0–1 evidence: `docs/v6/PROVIDER_PLATFORM_PHASE1_REPORT.md`
- Phase 2 evidence: `docs/v6/PROVIDER_PLATFORM_PHASE2_REPORT.md`
- Phase 3 evidence: `docs/v6/PROVIDER_PLATFORM_PHASE3_REPORT.md`
- Customer-facing changes: `CHANGELOG.md`
- Security boundaries and reporting: `SECURITY.md`
