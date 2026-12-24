# LLMSwap v6 threat model

Status: **unreleased working-tree review, 2026-08-06**. This document does not
authorize a commit, tag, publication, provider call, or deployment.

## Security objective

LLMSwap must keep model selection, outbound data decisions, and tool execution
under deterministic local control. A provider or model may propose content and
tool calls, but it cannot authorize a side effect, broaden the caller's policy,
or silently move protected data across a trust boundary.

## Protected assets

- provider credentials, MCP credentials, and environment secrets;
- prompts, files, tool arguments/results, structured data, and workspace state;
- local filesystem and network authority available to MCP subprocesses;
- correctness of provider/model routing and declared output contracts;
- integrity of tool definitions, approval decisions, and execution targets;
- availability, cost, rate limits, and bounded local resources;
- audit evidence that is useful without becoming a secret store.

## Actors and assumptions

- The caller and application policy are trusted to make authorization choices.
- Provider responses, model-generated tool calls, and tool results are untrusted.
- Remote MCP servers are untrusted unless the application explicitly establishes
  trust. Their annotations remain hints even after transport authentication.
- Local MCP servers are separate programs and can be malicious or compromised.
  They run with the current operating-system user's authority unless separately
  sandboxed by the caller.
- Provider SDKs, MCP packages, and other dependencies are supply-chain inputs.
- An externally supplied async MCP client is a separate transport boundary. It
  must enforce wire-level body/frame limits before returning an SDK model;
  LLMSwap bounds discovery time, pages, cursors, tool count/bytes, and schema
  work after that client returns.
- Local users with permission to read the process memory are outside LLMSwap's
  application-level isolation guarantee.

## Trust boundaries

```mermaid
flowchart LR
    U[Caller] --> P[Local data and routing policy]
    P -->|protected prompt| L[Remote provider or local model]
    L -->|untrusted response/tool proposal| G[Execution Guard]
    G -->|deny| D[Local denial]
    G -->|exact authorized invocation| M[MCP server]
    M -->|bounded transport frame/body| O[Result validation/data policy]
    O -->|protected continuation| L
    P --> E[Secret-safe evidence]
    G --> E
    O --> E
```

Separate controls apply at each crossing. TLS does not make a remote server
trusted, a valid JSON Schema does not make content factually correct, and a
model's request is never user approval.

## Required invariants

1. Pre-dispatch definition, argument, approval, policy, replay, target, or guard
   errors fail closed. A post-dispatch result rejection cannot undo a side
   effect that the MCP server already performed.
2. A hard policy denial cannot be overridden by `approved=True`, an approval
   callback, MCP annotations, or CLI `--yes`.
3. Approval applies to one immutable server/tool/schema/arguments/call-ID
   snapshot. Its fingerprint is atomically consumed before dispatch, including
   failed and cancelled calls; reuse is denied.
4. The exact captured MCP connection is used at dispatch; registry replacement
   cannot redirect an approved invocation.
5. External JSON Schema references are never retrieved. The supported MCP
   subset is absent dialect, Draft 2020-12, 2019-09, or Draft 7. Regex,
   `uniqueItems: true`, conditional/dependency/unevaluated keywords, excessive
   applicators/collections/instances/work, unsupported dialects, and cyclic
   references are rejected before validator work.
6. Arguments, results, credentials, provider bodies, and secret-bearing
   exception chains are excluded from default lifecycle events and diagnostics.
   Event argument correlations use a per-guard keyed digest.
7. CLI attempts/rounds, argument/result bytes, discovery catalogs/cursors,
   transport frames/bodies/queued bytes, and compact outbound messages are
   bounded. One monotonic deadline covers serialization, send, and receive.
   Custom synchronous backends remain responsible for honoring the timeout
   value supplied by the guard.
8. MCP output is untrusted and crosses the provider boundary only after result
   validation and the configured outbound data policy.
9. Provider fallback never implicitly dispatches a tool. A repeated side effect
   requires a newly prepared invocation and remains the application's policy and
   run-budget responsibility.
10. Closing a client attempts to close every MCP server even when another close
    operation fails.

## Threats, controls, and residual risk

| Threat | v6 control | Residual risk / required operator action |
|---|---|---|
| Prompt injection requests a destructive tool | Model request is a proposal; deny-first policy and exact approval gate dispatch | A user can still deliberately approve a harmful call; approval UI must show a safe, useful summary |
| Tool argument smuggling or schema weakening | Complete immutable schema, local validation, definition digest, size bound, stale-definition rejection | JSON Schema expresses shape, not business authorization; applications still need domain policy |
| Approval replay or TOCTOU redirect | Atomic one-use fingerprint ledger before dispatch, definition recheck, and captured connection identity | Multi-process authorization, server-side idempotency, and persistent grants are not provided |
| Alias or `readOnlyHint` claims authority | Allow rules match only canonical `server:remote_tool`; aliases and annotations never grant authority; deny rules may still use either identity | Canonical policy still depends on the application assigning trustworthy server labels |
| Schema causes retrieval or CPU denial | Safe dialect subset; non-local/cyclic references, regex and high-complexity keywords rejected; size/depth/node/applicator/instance/work budgets run before validation | This is intentionally not full JSON Schema; future keywords require security review before support |
| Tool result contains secrets or injection | Result byte bound, declared output validation, outbound data policy before provider continuation | Data detection is conservative, not a complete DLP or prompt-injection solution |
| Server returns an error as normal output | MCP `isError` becomes a sanitized execution failure | A side effect may already have occurred before an error or invalid result is returned |
| Infinite or expensive agent loop | Each CLI user request has five-round and twenty-attempt limits; failed and post-dispatch-invalid calls consume the budget | A long interactive session and SDK applications still need their own cumulative cost/call policy |
| Credential inheritance by subprocess | Stdio uses a minimal environment unless explicit inheritance is requested | Explicitly supplied environment values become the server's responsibility |
| Remote SSRF or credential-in-URL | HTTPS except loopback; userinfo/query/fragment rejection; URL-free info logs; IP/DNS checks; private-network opt-in; no redirects | DNS can change after validation; network egress controls remain the strongest boundary |
| Oversized or notification-flooding MCP response | Bounded stdio/HTTP/SSE input and cumulative queued bytes, strict response envelopes, compact bounded outbound messages, and one monotonic send/receive deadline | Modern Streamable HTTP is not implemented; local OS/network isolation remains important |
| Duplicate/malformed/oversized tool definitions | Cumulative catalog/cursor/page/count bounds, incremental discovery, preflight limits, per-tool isolation, linear-time deterministic aliases, and no silent overwrite | A hostile server can make discovery fail closed; externally supplied async clients must bound their own wire reads |
| Logs become a secret store | Stable codes, bounded identities, and keyed event digests instead of arguments/results | Application-provided event handlers decide their own storage and retention |
| Dependency or MCP package compromise | Dependency audits, security scan, commit-SHA-pinned CI actions, version-pinned demo MCP package, and clean wheel test | The demo has no npm lockfile for transitive dependencies; production deployments should lock and review their own full dependency graph |
| Release bypasses validation | A production tag must match the package version and be on `main`; build waits for blocking tests/coverage/audits and the full Python/OS matrix; GitHub Release creation waits for PyPI success; dispatch is TestPyPI-only | GitHub environment protection and trusted-publishing configuration must be enforced in repository settings |

## Execution sequence

```mermaid
sequenceDiagram
    participant L as Model/provider
    participant C as LLMSwap client
    participant G as Execution Guard
    participant A as Application/user
    participant M as MCP server
    L->>C: tool name, call ID, arguments
    C->>G: immutable definition + invocation snapshot
    G->>G: schema, digest, size, and policy checks
    alt denied or invalid
        G-->>C: safe local denial/error
    else approval required
        G->>A: exact immutable invocation
        A-->>G: yes or no
        G->>G: recheck target + atomically consume fingerprint
        G->>M: exact single tools/call
        M-->>G: untrusted result
        G->>G: error, byte, and output-schema checks
        G-->>C: accepted result
    else policy allows
        G->>G: recheck target + atomically consume fingerprint
        G->>M: exact single tools/call
    end
```

## Deliberate non-goals for v6

- hosted key custody or a hosted gateway;
- reusable signed approval grants, principals, or persistent workflow state;
- an autonomous multi-step plan as an authorization authority;
- a general sandbox for arbitrary MCP server code;
- complete DLP, malware detection, or factual correctness guarantees;
- silent automatic trust of remote servers or their annotations;
- unbounded parallel or background side-effect execution.

## Release verification

Before release, evidence must include:

- full supported Python/OS CI matrix and frozen public compatibility tests;
- deterministic unit, SDK, CLI, real-stdio, and loopback-network MCP tests;
- approval denial, hard-deny override attempts, malformed definitions/arguments,
  duplicate names, target replacement, timeout/cancellation, hostile results,
  output-schema failure, and cleanup cases;
- no unresolved high/critical dependency vulnerability or medium/high static
  security finding;
- sdist/wheel metadata checks and a clean installation/import;
- exact default model IDs rechecked against official provider sources;
- bounded opt-in live checks for configured providers without fallback;
- an independent review of this threat model and the final diff.

## Current residual blockers

- Hosted CI has not run on the current uncommitted working tree.
- Most remote provider credentials are unavailable locally; Gemini's configured
  key fails authentication.
- Production GitHub environment-protection and trusted-publishing settings
  cannot be proven from repository files alone.
- Modern MCP Streamable HTTP and server-initiated requests are outside this
  release candidate.
- Operating-system sandboxing of third-party MCP servers remains the deployer's
  responsibility.
