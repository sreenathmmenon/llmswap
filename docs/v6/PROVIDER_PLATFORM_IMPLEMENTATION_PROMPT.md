# LLMSwap provider platform implementation prompt

Status: **Phase 0 and Phase 1 executed locally on 2026-08-05**
The result is recorded in
[`PROVIDER_PLATFORM_PHASE1_REPORT.md`](PROVIDER_PLATFORM_PHASE1_REPORT.md).
The later-phase template remains unapproved.

```text
Implement Phase 0 and Phase 1 only from
docs/v6/PROVIDER_PLATFORM_PLAN.md on the v6 development branch.

Before editing:
1. Re-read the full plan and inspect the current git status. Preserve all
   user-owned and unrelated changes.
2. Restate the exact scope, compatibility promises, security boundaries, files
   expected to change, and test commands.
3. Do not start if any of the eight owner decisions in the plan is unresolved.

Required outcome:
- Capture golden compatibility behavior for all ten current providers and the
  SDK/CLI/config/routing/Best Answer/Arena surfaces named in Phase 0.
- Add typed provider, deployment, model, capability-evidence, and price schemas.
- Add one factory used by both sync and async construction.
- Add a common secure HTTP transport foundation.
- Add config schema v4 reading and migration with recovery backup and exact
  preservation of customer model choices.
- Keep provider_registry.py, existing provider class imports, LLMClient, CLI
  --provider behavior, and all current ten providers compatible.
- Do not expose or claim support for any new provider in these phases.

Architecture constraints:
- Keep provider, deployment, model family, deployed model, protocol, and
  capability evidence as separate concepts.
- Keep provider model IDs opaque. Use deployment:model-id and split only on the
  first colon.
- Share request/response/error codecs; use distinct native sync and async
  transports. Do not run an async event loop inside the sync API.
- Do not add provider-specific if/elif branches to either client.
- Do not create one adapter per OpenAI-compatible provider.
- Secrets must be references/environment values and must never be serialized,
  logged, included in errors, or added to fixtures.
- Fixed vendor endpoints remain pinned. Custom public endpoints require HTTPS;
  HTTP is loopback-only; private/link-local destinations require explicit
  opt-in; URL credentials are rejected; redirects are disabled by default.
- Capability requirements fail closed when support is unknown.
- Unknown cost is not zero cost.

Testing requirements:
- Write tests before or with each behavior change.
- Run the Phase 0 golden suite, schema/factory unit tests, sync/async parity
  tests, config migration fixtures, URL/SSRF/redirect/proxy/secret-canary tests,
  existing full tests, formatting, lint, type checks, Bandit, pip-audit, package
  build, wheel-content checks, and a clean-wheel import smoke test.
- Tests must not read ~/.env, make paid provider calls, or require network.
- Do not lower coverage or turn a failing check into continue-on-error.
- Report commands, pass/fail/skip counts, coverage, and any untested risk.

Delivery rules:
- Keep changes in small logical commits but do not push, tag, publish, create a
  release, or update version metadata.
- Stop after Phase 1 and provide a file-by-file change report, compatibility
  evidence, security evidence, test results, remaining risks, and the proposed
  Phase 2 prompt.
- If compatibility or security cannot be preserved, stop and ask for an owner
  decision instead of silently changing the contract.
```

## Later phase prompt template

After Phase 1 is accepted, each later phase should be authorized separately:

```text
Implement Phase <N> only from docs/v6/PROVIDER_PLATFORM_PLAN.md, starting from
the accepted prior-phase commit. Do not release, tag, publish, or widen scope.
List the specific providers/capabilities in this phase, their official docs,
support level, deterministic conformance cases, authorized live tests, security
constraints, compatibility fixtures, and exit gate before editing. Stop when
the phase exit gate is met and report all evidence for owner review.
```
