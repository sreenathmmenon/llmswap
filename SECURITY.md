# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities through GitHub's private vulnerability
reporting for this repository. Do not include live API keys, customer prompts,
provider responses, or other sensitive data in a public issue.

For ordinary bugs and feature requests, use the public issue tracker.

## Data flow

LLMSwap is an in-process local client, not a hosted relay operated by the
project. A normal remote-provider request follows this path:

```text
Your process -> LLMSwap -> provider API selected by you
```

Your prompt and any supplied tool results are sent directly to that provider.
Provider retention, training, regional, and compliance terms are controlled by
your provider account and contract. Ollama requests remain local when the
Ollama server itself is local.

Provider clients read API keys from environment variables (or optional OS
Keyring references via `llmswap[keyring]`). Every LLMSwap CLI entry point also
discovers a project `.env` and `~/.env` without overriding explicitly exported
values; direct SDK construction continues to follow the process environment or
an explicit `api_key`. Keep dotenv files outside version control and restrict
their file permissions. Diagnostic output reports whether a key exists but does
not print its value.

Gemini accepts `GOOGLE_API_KEY` and `GEMINI_API_KEY`; when both exist,
`GOOGLE_API_KEY` takes precedence. Remove stale duplicates so credential
rotation cannot leave an unexpected higher-precedence key active.

## Outbound data policies (DLP firewall)

The v6 runtime inspects prompts, chat messages, structured schemas, and MCP
tool arguments before they cross a provider or tool boundary. It uses AST-aware
structured traversal so nested objects and JSON key-value secrets are inspected
without breaking payload structure. Findings record only categories and offsets,
never the matched sensitive values.

- `balanced` blocks likely credentials (API keys, AWS/GitHub/GitLab/Slack/Stripe/HuggingFace tokens, JWTs, private keys, and secret JSON fields) and warns about personal identifiers.
- `strict` blocks every supported credential and personal-identifier finding.
- `redact` replaces detected values before sending.
- `off` disables inspection for an explicit compatibility choice.

### Immutable environment floor (`LLMSWAP_MIN_DATA_POLICY`)

Operators can set `LLMSWAP_MIN_DATA_POLICY` (for example, `balanced`, `redact`,
or `strict`) to enforce a process-wide minimum policy floor. Callers cannot
downgrade below this floor in code or CLI flags (for example, requesting `off`
when the floor is `balanced` or `strict` is rejected or raised to the enforced
minimum).

Detection is a defense-in-depth safety net, not a complete enterprise DLP
appliance. It can produce false positives and cannot recognize every
confidential value.

## Unified HTTP transport and SSRF protection

Built-in `httpx` providers, OpenAI-compatible presets, custom endpoints, catalog
sync, and MCP Streamable HTTP share a hardened transport layer:

- `follow_redirects=False` and `trust_env=False` by default to prevent redirect-based SSRF bypasses and unintended proxy/credential leakage from ambient environment variables.
- DNS pinning validates resolved IP addresses before establishing connections and binds connections to the validated target address to reduce DNS rebinding risk.
- Bounded response and streaming byte limits prevent unbounded memory consumption from hostile or malformed endpoints.
- Recursive address unwrapping normalizes IPv4-mapped IPv6, 6to4, Teredo, and NAT64 representations before applying destination checks.
- Cloud metadata and link-local ranges are unconditionally blocked, even when private network access (`allow_private_network=True`) is explicitly enabled for self-hosted endpoints:
  - `169.254.0.0/16` (IPv4 link-local and AWS/GCP/Azure IMDS `169.254.169.254`)
  - `fe80::/10` (IPv6 link-local)
  - `fd00:ec2::254` (AWS IPv6 IMDS)
  - `2002:a9fe:a9fe::` (6to4-encoded `169.254.169.254`)
  - `64:ff9b::169.254.169.254` (NAT64-encoded `169.254.169.254`)
  - `100.100.100.200` (Alibaba Cloud metadata)
  - `192.0.0.192` (Oracle Cloud metadata)

## Best Answer

Best Answer has two phases:

```text
Prompt -> 2 to 5 candidate requests (parallel)
       -> anonymized candidate text + original prompt -> judge request
       -> Best Answer + agreement + disagreements + cautions
```

By default, candidates and judge use the same provider/model. If selected
candidates would cause their outputs to be sent to a judge on another provider,
LLMSwap stops unless `allow_cross_provider_sharing=True` or
`--allow-cross-provider-sharing` is explicitly set.

Candidate names are replaced with neutral labels before judging, and candidate
text is delimited and treated as untrusted data in the synthesis prompt. This
reduces bias and prompt-injection risk but does not eliminate it. Do not use
cross-provider mode for data that every selected provider is not authorized to
receive.

Model agreement is not a factual guarantee. For medical, legal, financial,
safety-critical, or other high-impact decisions, verify claims against primary
sources and use qualified human review.

## Local Arena (`llmswap web`)

The optional Flask Arena UI (`llmswap[web]`) is never imported by the core SDK
and binds only to loopback (`127.0.0.1`). Each launch generates a random
single-use bootstrap token with a 60-second TTL, prints/opens a URL carrying
the token in the URL fragment (`#bootstrap=...`), and exchanges it once for a
session bearer token stored in port-isolated `window.sessionStorage` (sent via
request header rather than ambient localhost cookies).

The server enforces strict RFC 9110 `Host` header validation (rejecting
non-loopback hosts and `@` userinfo tricks), foreign `Origin` checks, and
cross-site request rejection. `/health` is intentionally unauthenticated for
local readiness checks while still enforcing the `Host` boundary.

Provider comparisons and Best Answer synthesis have a total deadline. Python
cannot forcibly stop a provider SDK thread already inside blocking native code,
so timed-out workers retain one slot until they finish; a separate bounded
worker semaphore prevents repeated deadlines from creating unbounded work.

## MCP and tools

An MCP server or tool can read data or perform actions with the permissions of
the process running it. Use trusted MCP servers, inspect their source and
requested arguments, grant the narrowest filesystem/network permissions, and
avoid exposing credential directories.

Tool output is untrusted input to the model. LLMSwap wraps tool outputs with
randomized per-invocation nonce-tagged XML framing (`<untrusted_tool_output_...>`)
to help separate untrusted tool payloads from system instructions. Always
validate tool arguments before execution and validate model-produced data
before it reaches a sensitive system.

### Execution Guard and 3-line middleware (`guard_mcp_session`)

In v6, MCP tool calls are separated from tool execution. Both native LLMSwap
clients and external official MCP SDK sessions wrapped with
`guard_mcp_session(...)` pass through `ExecutionGuard`:

- Captures an immutable `ToolInvocation` with SHA-256 digests bound to both the discovered tool definition and normalized arguments.
- Evaluates deterministic deny-first rules against canonical `server:remote_tool` identities. MCP annotations and provider-facing aliases are untrusted hints and never grant execution authority.
- Validates arguments against the complete discovered JSON Schema before dispatch.
- Runs inline approval callbacks against the exact invocation for mutating or unapproved tools immediately before dispatch.
- Atomically consumes the invocation before the backend starts, preventing replay of the same call ID or fingerprint even if the backend fails or is cancelled.
- Enforces declared output schemas, server-reported errors, result size limits, and timeout bounds before returning a result.

The CLI asks before each call unless the user explicitly approves all calls for
that session, and displays a redacted proposal unless quiet mode was requested.
Non-interactive calls fail closed without `--yes`, and local call and round
limits prevent unbounded tool loops. Lifecycle events contain correlation IDs,
names, digests, and stable reason codes, never raw arguments or results.

### OS sandboxing for local stdio MCP (`SandboxPolicy`)

Stdio subprocesses receive a minimal environment by default so provider API
keys are not silently inherited. For stronger local isolation, pass a
`SandboxPolicy` to `MCPClient.connect_stdio(...)`:

- On macOS, wraps the subprocess in Seatbelt (`sandbox-exec`).
- On Linux, wraps the subprocess in Bubblewrap (`bwrap`).
- Supports ephemeral `0700` `HOME` directory isolation and default-deny outbound networking (`allow_network=False`).

### Streamable HTTP and JSON Schema bounds

Official MCP Streamable HTTP (`connect_streamable_http`) runs behind the
unified SSRF/IPv6/cloud-IMDS transport boundary: remote URLs require HTTPS
except for localhost, reject embedded credentials, query strings, fragments,
and unsafe literal or DNS-resolved destinations, and do not follow redirects.
Pass remote credentials in headers.

The MCP and structured-output JSON Schema validator intentionally accepts only
an absent dialect, Draft 2020-12, Draft 2019-09, or Draft 7. It rejects
external or cyclic references, regex-bearing schemas, `uniqueItems: true`,
`contains`, conditionals, dependency/unevaluated keywords, excessive applicator
branches or collections, oversized instances, and validation plans above the
local work budget. Tools with unsupported schemas are skipped during discovery.
This subset is a security boundary, not full JSON Schema compatibility.

`llmswap.mcp.MCPClient.call_tool()` is a low-level transport primitive. It does
not run `ExecutionGuard` or ask for approval; security-sensitive applications
should dispatch through `guard_mcp_session(...)` or the governed
`LLMClient`/`AsyncLLMClient` APIs.

## Storage, audit logs, and sanitization

LLMSwap makes zero background network calls on import or client initialization
and writes no hidden conversation journals or analytics files.

- Configuration (`~/.llmswap/config.yaml`), opt-in model catalog cache (`~/.llmswap/catalog_cache.json`), and `AuditLogger` JSONL logs are written to user-only directories (`0700`) with mode `0600` and `O_NOFOLLOW` symlink protection where supported, using atomic replacements to avoid partial-file corruption.
- `AuditLogger` records structured operational metadata (provider, model, token counts, policy actions, digests) without storing raw API keys or sensitive prompt contents.
- CLI and tabular exports sanitize terminal ANSI escape sequences and CSV formula prefixes.
- Review any exported logs, eval datasets, or diagnostic bundles before sharing them, and keep `.env` files out of version control.

## Dependency and release hygiene

- Install from the official `llmswap` PyPI project or this repository.
- Pin versions in controlled environments and review release notes before upgrading.
- Run `llmswap doctor` and `llmswap models check` after installation; use `llmswap doctor --live` only when real provider calls are acceptable.
- Keep provider SDKs and MCP servers current, and remove credentials that are no longer required.
- CI actions are pinned to reviewed commit SHAs and Dependabot tracks Python and action updates. Production releases publish via PyPI Trusted Publishing with SLSA Build Level 3 provenance attestations, CycloneDX SBOMs, and `SHA256SUMS` after full multi-OS (Ubuntu, Windows, macOS) and Python 3.11/3.12/3.13 test, Bandit, and `pip-audit` gates pass.
