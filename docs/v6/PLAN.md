# LLMSwap v6 product plan

Status: **implemented as an unreleased release candidate on `v6-development`**.
Nothing in this plan authorizes a tag, package upload, website launch, or release.

The provider/catalog refactor is tracked separately in
[Provider platform expansion plan](PROVIDER_PLATFORM_PLAN.md). Phases 0–3 are
implemented on this unreleased branch; remaining expansion and release work is
still gated by its plan and review evidence.

## Product decision

LLMSwap v6 makes multi-provider AI dependable at the point where a request
leaves a person's machine. Its primary job is no longer only “one interface for
many providers”; it is to select an eligible model, enforce the caller's data
boundary, return a result in the required shape, and show what happened.

The release is for anyone who needs to use an LLM reliably—inside an
application, from a terminal, in an automated workflow, or with MCP tools.

## Outcomes

1. A user can express the outcome they value: balanced, quality, speed, cost,
   private/local, or research.
2. Routing is deterministic, capability-aware, restricted to configured
   providers, honors configured model overrides, and is explainable before or
   after a request.
3. Credentials do not leave the machine accidentally. Personal identifiers are
   visible as policy findings without LLMSwap retaining their values.
4. Applications can request schema-validated JSON with bounded repair attempts.
5. MCP tools never execute merely because a model requested them. Tool arguments
   are validated and a human or application policy must approve execution.
6. Logs, configuration, model settings, and workspace state are private by
   default and written atomically where practical.
7. The direct `LLMClient` API remains available for explicit provider control.

## Architecture

```mermaid
flowchart LR
    A[SDK or llmswap run] --> B[Data policy]
    B -->|block| X[Local policy error]
    B -->|allow, warn, or redact| C[Capability router]
    C --> D[Eligible route 1]
    C --> E[Eligible route 2]
    D --> F[Provider adapter]
    E --> F
    F --> G{Output contract?}
    G -->|No| H[LLM response]
    G -->|JSON Schema| I[Parse and validate]
    I -->|bounded repair| F
    I -->|valid| J[Structured result]
    H --> K[Route and policy evidence]
    J --> K
```

The v6 runtime is additive. Existing applications can continue to use
`LLMClient`; new applications use `LLMSwap.run()` or `llmswap run`.

## Request workflow

```mermaid
sequenceDiagram
    participant U as Caller
    participant P as Data policy
    participant R as Router
    participant L as Provider
    participant V as Validator
    U->>P: prompt + policy
    P-->>U: block locally (when violated)
    P->>R: protected prompt
    R-->>U: selected provider/model + reasons
    R->>L: request
    alt normal text
        L-->>U: response + routing evidence
    else structured result
        L->>V: candidate JSON
        V->>L: validation errors (bounded retry)
        V-->>U: validated data + response evidence
    end
```

## MCP trust boundary

```mermaid
flowchart LR
    L[LLM requests tool] --> S[Immutable invocation snapshot]
    S --> V[Validate complete schema and integrity]
    V -->|invalid| E[Local validation error]
    V -->|valid| P[Deterministic execution policy]
    P -->|deny| D[Denial returned to model]
    P -->|allow| M[MCP server]
    P -->|approval required| A[Exact inline approval]
    A -->|deny| D
    A -->|approve| M
    M --> T[Tool result treated as untrusted]
    T --> O[Size and output-schema validation]
    O --> L
```

- Local MCP subprocesses receive a minimal environment. Provider keys and other
  parent-process secrets are not inherited unless explicitly supplied.
- Remote MCP requires HTTPS except for localhost. URL credentials and unsafe IP
  destinations are rejected; private IP access requires explicit opt-in.
- Duplicate tool names cannot silently replace the first registered tool.
- MCP annotations and provider-facing aliases never authorize execution;
  automatic allow rules require canonical `server:remote_tool` identities.
- Lifecycle events exclude raw arguments and results. Tool-call attempts,
  rounds, transport frames/queues, timeouts, argument sizes, result sizes, and
  the per-client replay ledger are bounded locally.
- `--yes` exists for deliberate automation and is visibly described as unsafe
  for untrusted servers.

## Public v6 surface

### Python

```python
from llmswap import LLMSwap

swap = LLMSwap(profile="balanced", data_policy="balanced")
result = swap.run("Summarize the operational risks")
print(result.content)
print(result.route.to_dict())
```

Structured result:

```python
schema = {
    "type": "object",
    "required": ["risk", "actions"],
    "properties": {
        "risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "actions": {"type": "array", "items": {"type": "string"}},
    },
}
result = swap.run("Assess this rollout", schema=schema)
print(result.data)
```

### CLI

```bash
llmswap run "Summarize this decision" --profile balanced --explain-route
llmswap run "Keep this analysis local" --profile private
llmswap run "Extract this invoice" --schema invoice.schema.json --format json
llmswap run "Show the planned route" --profile cost --dry-run
llmswap --provider openai run "Use this exact route" --model gpt-5.6
```

## Compatibility and migration

- Package/config version: `6.0.0rc1` / config schema 4.
- Existing custom provider model selections are preserved.
- The generated-output permission default migrates from `0644` to `0600`.
- v5 `ask`, `chat`, `best`, Arena, provider diagnostics, and direct SDK APIs
  remain available.
- MCP execution semantics intentionally change: requesting a tool is not approval
  to execute it.

## Release gates

Do not release v6 until all are true:

- full supported Python/OS test matrix is green, with security tests mandatory;
- a dependency audit has no unresolved high or critical finding;
- live opt-in smoke tests pass for every configured provider default;
- each model default is rechecked against official provider documentation;
- migration is tested from v5.5, v5.6, and v5.7 configuration fixtures;
- MCP is tested against at least filesystem and one networked server, including
  approval denial, malformed arguments, duplicate names, and subprocess cleanup;
- Arena and async clients enforce the documented v6 policy contract;
- threat model and security policy receive an independent review;
- no release tag, PyPI upload, Homebrew update, or website launch occurs before
  an explicit owner decision.

## Validation snapshot (2026-08-07)

Completed locally:

- 626 tests pass with 7 environment-dependent skips; total coverage is 61.41%
  against a 32% enforced baseline;
- Bandit reports no medium/high-severity finding, and `pip-audit` reports no
  known dependency vulnerability;
- source distribution and wheel build successfully, metadata passes `twine
  check`, and the wheel installs with its new JSON Schema dependency and imports
  the public Execution Guard API in a clean virtual environment;
- compilation, critical Ruff, Black, focused MyPy, Bandit, workflow-YAML, and
  diff-integrity checks pass for the new execution and MCP protocol boundary;
- deterministic real-subprocess stdio, loopback legacy HTTP, oversized
  stdio/HTTP/SSE, queue-flood, notification-deadline, protocol, replay, and
  schema-adversary tests pass; the pinned filesystem server accepts all 14
  advertised definitions and completes a governed read;
- live OpenAI text and schema-validated requests pass, including explainable
  fallback; live Sarvam verification passes;
- data-policy blocking is confirmed before provider execution.

Known release blockers:

- Google rejects the externally managed Gemini credential currently in
  `~/.env` with `API_KEY_INVALID` (HTTP 400); code-side alias resolution,
  dotenv discovery, diagnostics, and no-fallback verification are complete;
- six remote providers are not configured in the validation environment;
- the full hosted Python/OS matrix and production GitHub environment settings
  remain external release evidence.

## Deliberately deferred

- A hosted gateway or hosted key vault. LLMSwap remains BYOK and local-first.
- Automatic factual correctness claims. Schema validity and model agreement do
  not prove that content is true.
- Silent “AI chooses everything” routing. v6 routing is deterministic and
  inspectable.
- Unbounded autonomous MCP execution.
- Provider-native structured-output optimizations. The first v6 contract is a
  portable validator that works consistently across adapters; native fast paths
  can follow after adapter-level conformance tests.
