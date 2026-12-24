# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities through GitHub's private vulnerability
reporting for this repository. Do not include live API keys, customer prompts,
provider responses, or other sensitive data in a public issue.

For ordinary bugs and feature requests, use the public issue tracker.

## Data flow

LLMSwap is a local client, not a hosted relay operated by the project. A normal
remote-provider request follows this path:

```text
Your process -> LLMSwap -> provider API selected by you
```

Your prompt and any supplied tool results are sent to that provider. Provider
retention, training, regional, and compliance terms are controlled by your
provider account and contract. Ollama requests can remain local when the Ollama
server itself is local.

Provider clients read API keys from environment variables. Every LLMSwap CLI
entry point also discovers a project `.env` and `~/.env` without overriding
explicitly exported values; direct SDK construction continues to follow the
process environment or an explicit `api_key`. Keep dotenv files outside version
control and restrict their file permissions. Diagnostic output reports whether
a key exists but does not print its value.

Gemini accepts `GOOGLE_API_KEY` and `GEMINI_API_KEY`; when both exist,
`GOOGLE_API_KEY` takes precedence. Remove stale duplicates so credential
rotation cannot leave an unexpected higher-precedence key active.

## v6 outbound data policies

The v6 runtime inspects text before it crosses a provider boundary. It records
only finding categories and offsets, never the matched sensitive values.

- `balanced` blocks likely credentials and warns about personal identifiers.
- `strict` blocks every supported credential and personal-identifier finding.
- `redact` replaces detected values before sending.
- `off` disables inspection for an explicit compatibility choice.

Detection is a safety net, not a complete data-loss-prevention system. It can
produce false positives and cannot recognize every confidential value.

## Best Answer

Best Answer has two phases:

```text
Prompt -> 2–5 candidate requests (parallel)
       -> anonymized candidate text + original prompt -> judge request
       -> Best Answer + agreement + disagreements + cautions
```

By default, candidates and judge use the same provider/model. If selected
candidates would cause their outputs to be sent to a judge on another provider,
LLMSwap stops unless `allow_cross_provider_sharing=True` or
`--allow-cross-provider-sharing` is explicitly set.

Candidate names are replaced with neutral labels before judging and candidate
text is delimited and treated as untrusted data in the synthesis prompt. This
reduces bias and prompt-injection risk but does not eliminate it. LLMSwap does
not automatically redact personal, confidential, regulated, or secret content.
Do not use cross-provider mode for data that every selected provider is not
authorized to receive.

Model agreement is not a factual guarantee. For medical, legal, financial,
safety-critical, or other high-impact decisions, verify claims against primary
sources and use qualified human review.

## Local Arena

Arena binds only to loopback. Each production launch generates a random access
token, prints/opens a tokenized bootstrap URL, and moves the token to an
HttpOnly, SameSite=Strict cookie. It rejects non-loopback Host headers, foreign
Origins, and cross-site browser requests. `/health` is intentionally unauthenticated
for local readiness checks but still enforces the Host boundary.

Provider comparisons and Best Answer synthesis have a total deadline. Python
cannot forcibly stop a provider SDK thread already inside blocking native code,
so timed-out workers retain one slot until they really finish; a separate bounded
worker semaphore prevents repeated deadlines from creating unbounded work.

## MCP and tools

An MCP server or tool can read data or perform actions with the permissions of
the process running it. Use trusted MCP servers, inspect their source and
requested arguments, grant the narrowest filesystem/network permissions, and
avoid exposing credential directories. Local stdio MCP is the verified path;
legacy remote transport support remains experimental.

Tool output is untrusted input to the model. Validate tool arguments before
execution and validate model-produced data before it reaches a sensitive system.

In v6, MCP tool calls are separated from tool execution. The Execution Guard
captures an immutable invocation, validates the complete discovered JSON Schema,
checks definition and argument digests, evaluates a deterministic deny-first
policy, and only then asks for approval when required. Approval callbacks run
inline against the exact invocation immediately before dispatch. The invocation
is atomically consumed before the backend starts, preventing reuse of the same
call ID/fingerprint even when the backend fails or is cancelled. The one-call
`approved=True` compatibility path remains subject to schema validation,
integrity checks, replay protection, execution limits, and hard policy denials.

The CLI asks before each call unless the user explicitly approves all calls for
that session. Even then, it displays a redacted proposal unless quiet mode was
requested. Non-interactive calls fail closed without `--yes`, and local call and
round limits prevent unbounded tool loops. Lifecycle events contain correlation
IDs, names, digests, and stable reason codes, but not raw arguments or results.

MCP annotations and provider-facing aliases are untrusted hints and never grant
execution authority. Automatic allow rules require the canonical
`server:remote_tool` identity. Declared output schemas, server-reported errors,
result size limits, and timeout bounds are enforced before a result is returned.
Stdio subprocesses get a minimal environment by default so provider keys are not
silently inherited. Remote URLs require HTTPS except for localhost and reject
embedded credentials, query strings, fragments, and unsafe literal or
DNS-resolved IP destinations by default. Pass remote credentials in headers;
redirects are not followed across this boundary.

The MCP schema validator intentionally accepts only an absent dialect, Draft
2020-12, Draft 2019-09, or Draft 7. It rejects external/cyclic references,
regex-bearing schemas, `uniqueItems: true`, `contains`, conditionals,
dependency/unevaluated keywords, excessive applicator branches or collections,
oversized instances, and validation plans above the local work budget. Tools
with unsupported schemas are skipped during discovery. This subset is a
security boundary, not full JSON Schema compatibility.

`llmswap.mcp.MCPClient.call_tool()` is a low-level transport primitive. It does
not run the Execution Guard or ask for approval; security-sensitive applications
should dispatch through the governed `LLMClient`/`AsyncLLMClient` APIs.

## Logs, cache, and workspace files

Prompts, responses, tool results, and project context may be sensitive. Review
local cache, analytics, logs, and `.llmswap/` workspace files before sharing a
project or diagnostic artifact. Add `.env` and any sensitive workspace or
generated output files to source-control ignore rules as appropriate.

v6 creates LLMSwap-owned directories with user-only permissions and writes
configuration, registry, model settings, and new workspace files as mode `0600`
where supported. Critical replacements are atomic to reduce partial-file
corruption after interruption.

## Dependency and release hygiene

- Install from the official `llmswap` PyPI project or this repository.
- Pin versions in controlled environments and review release notes before
  upgrading.
- Run `llmswap doctor` after installation; use `--live` only when real provider
  calls are acceptable.
- Keep provider SDKs and MCP servers current, and remove credentials that are no
  longer required.
- CI actions are pinned to reviewed commit SHAs and Dependabot tracks Python and
  action updates. A production tag must match the package version and point to a
  commit on `main`; publication waits for blocking source, coverage,
  dependency-audit, static-security, and full supported Python/OS matrix gates.
  The GitHub Release is created only after PyPI succeeds. Manual dispatch can
  target TestPyPI but not production PyPI.
