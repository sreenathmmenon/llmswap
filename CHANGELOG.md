# Changelog

All notable changes to LLMSwap are documented in this file.

## [6.0.4] - 2026-12-28

### Streaming Reliability and CI Maintenance
* Surfaced mid-stream provider errors in OpenAI-compatible SSE streams (`error` frames and `finish_reason: "error"` after HTTP 200) as terminal `ErrorCategory.PROVIDER` events with a fixed safe message, stopping stream consumption without emitting `COMPLETE` or leaking raw error details (PR #32 by `@DX39062`, plus follow-up handling for `"choices": null` error frames).
* Updated pinned GitHub Actions SHAs across CI and release workflows (PR #31) and tightened `.github/dependabot.yml` to avoid unnecessary `pyproject.toml` lower-bound bump PRs.

## [6.0.3] - 2026-12-24

### Examples, Persona Use Cases, and PyPI Discoverability
* Added 7 live-verified simple-to-complex v6 runnable examples covering multi-provider swaps and portable reasoning, student/researcher/hackathon Pydantic study briefs, outbound DLP extraction, async streaming + OpenTelemetry + `0600` `AuditLogger`, multi-model Best Answer consensus, shadow eval migration gates, and OS-sandboxed MCP agent pipelines (`examples/v6_*.py`).
* Added a "Real-World Use Cases & Runnable Examples" showcase and PyPI downloads badge to `README.md` and refreshed `examples/README.md`.
* Expanded `pyproject.toml` PyPI keywords (78 test-backed, honest keywords across providers, 2026 models, multi-LLM routing, Best Answer, Arena, MCP security, DLP, Pydantic, and evals) to improve organic search discoverability on PyPI and search engines.

## [6.0.2] - 2026-12-24

### Bug Fixes (Live End-User Verification)
* Fixed `AnthropicProvider` and `AsyncAnthropicProvider` passing `output_config` (and Day-0 `provider_options`) on older supported Anthropic SDK releases (such as `anthropic==0.49.0`) by routing parameters absent from `messages.create()` into `extra_body` via `adapt_anthropic_sdk_kwargs()`.
* Fixed IPv6 loopback (`::1`) validation order in `validate_network_address()` so explicit loopback endpoints (such as local Ollama `http://localhost:11434` on macOS/IPv6) are no longer falsely rejected as reserved addresses, while keeping implicit loopback rebinding, unspecified, link-local, cloud metadata, and reserved ranges strictly blocked.
* Updated `llmswap doctor` to recommend exact optional extras (`pip install "llmswap[anthropic]"`, `llmswap[gemini]`, `llmswap[cohere]`, `llmswap[watsonx]`) and skip live API probes when a provider's optional SDK is missing instead of misclassifying `sdk_missing` as `invalid_key`; aligned `verify_provider()` to classify missing-SDK errors as `sdk_missing`.
* Added `--model` support (including `@fast`/`@flagship` aliases) to `llmswap ask` and forwarded explicit `model` selection through `LLMClient(provider="auto", model=...)`.
* Preserved built-in deprecation and retirement lifecycle notices in `check_model_lifecycle()` when raw provider `/v1/models` discovery (`llmswap models sync`) caches an unannotated `active` entry for a known deprecated model.

## [6.0.1] - 2026-12-24

### Documentation, Packaging Metadata, and Security Spec Clarity
* Updated public positioning across `README.md`, `pyproject.toml`, `llmswap/__init__.py`, and CLI `--help` (`llmswap/app.py`) to reflect the complete multi-provider SDK, CLI, comparison/eval suite, and in-process zero-trust security runtime (15+ built-in providers and presets).
* Added PyPI, Python 3.11+, MIT, and CI badges, a 5-row competitor comparison table, a complete 15+ Supported Providers and OpenAI-compatible presets table, an updated Quick Start progression, and the `llmswap web` CLI table entry.
* Refreshed `pyproject.toml` keywords (20 aligned, test-backed keywords) and converted README document links to full GitHub URLs for clean PyPI rendering.
* Moved low-level SSRF/IMDS CIDR ranges, DNS pinning, `O_NOFOLLOW`/`0600` file-handling guarantees, Draft 2020-12 JSON Schema bounds, and updated v6 Local Arena `#bootstrap=` session-storage authentication specifications into `SECURITY.md`.

## [6.0.0] - 2026-12-24

### Product Identity and Architecture
* Consolidated LLMSwap into a zero-trust, in-process LLM and MCP policy runtime for Python (no proxy required).
* Unified package version to a single source of truth (`llmswap/_version.py`) with PEP 561 `llmswap/py.typed`.
* Raised minimum Python requirement to Python 3.11 (`requires-python = ">=3.11"`).
* Slimmed core installation to 5 dependencies (`httpx`, `pydantic`, `PyYAML`, `python-dotenv`, `jsonschema`) and moved vendor SDKs and integrations (`anthropic`, `openai`, `google-genai`, `groq`, `cohere`, `ibm-watsonx-ai`, `mcp`, `otel`, `keyring`, `web`) to optional extras.
* Removed legacy bloat (~5,700+ LOC): `llmswap/workspace/`, `llmswap/cli_workspace.py`, `llmswap/analytics/`, `llmswap/metrics/`, unused `mcp/connection_pool.py` and `mcp/circuit_breaker.py`, and obsolete CLI commands (`review`, `debug`, `logs`, `generate`, `workspace`, `usage`, `costs`, `compare`).

### Security Lockdown
* Enforced `DataPolicy` mandatorily across `LLMClient`, `AsyncLLMClient`, `best_answer`, `shadow`, and CLI commands, with an un-downgradable `LLMSWAP_MIN_DATA_POLICY` environment floor (`HIGH-01`).
* Added AST-aware `DataPolicy.protect_structured()` to detect and redact JSON key-value secrets without corrupting JSON syntax, plus detectors for AWS, GitHub, GitLab, Slack, Stripe, HuggingFace, and JWT credentials (`HIGH-02`).
* Routed Ollama, AsyncOllama, Sarvam, AsyncSarvam, Watsonx URL validation, and all Ollama probes through hardened DNS-pinned `provider_platform/transport.py` (`follow_redirects=False`, `trust_env=False`, bounded responses), eliminating `requests` and `aiohttp` (`HIGH-03`).
* Unified SSRF address validation (`validate_network_address`) with recursive IPv4-mapped, 6to4, Teredo, and NAT64 unwrapping and unconditional cloud IMDS blocking (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `100.100.100.200`, `192.0.0.192`) even under `allow_private_network=True` (`HIGH-04`).
* Fixed MCP remote transport path prefix stripping via `join_endpoint_path()` (`HIGH-07`).
* Added pluggable OS sandboxing (`SandboxPolicy`) for MCP stdio subprocesses (macOS Seatbelt `sandbox-exec`, Linux `bwrap`, ephemeral `0700` `HOME`, default-deny network) (`MEDIUM-01`).
* Added randomized nonce-tagged XML framing (`wrap_untrusted_tool_output`) and banned blanket session auto-approval on mutating tools (`MEDIUM-02`).
* Added full-tree recursive secret scanning in `config.yaml` and optional `keyring:` credential resolution (`MEDIUM-03`), strict unanchored header secret filtering and bounded `Last-Event-ID` (`MEDIUM-04`), `O_NOFOLLOW` `0600` private file opening, ANSI/OSC terminal escape stripping, CSV formula sanitization (`MEDIUM-05`, `LOW-02`), iterative `InMemoryCache._deep_size` with policy/deployment key isolation and `raw_response` omission (`LOW-03`), bounded MCP `list_resources()`, `bytearray` incremental framing, and single-thread stream reading (`MEDIUM-07`).
* Eliminated RFC 6265 localhost cookies in the optional local Arena (`llmswap[web]`), replacing them with single-use 60s `#bootstrap=` exchange into port-isolated `sessionStorage` bearer headers (`HIGH-05`), enforced strict RFC 9110 `Host` validation rejecting `@` userinfo (`LOW-01`), and decoupled core from `llmswap/web/` so core has zero imports from the optional UI.
* Upgraded CI and release pipelines for Python 3.11 to 3.13, full-extras `pip-audit`, CycloneDX SBOM, `SHA256SUMS`, and SLSA Build Level 3 provenance (`MEDIUM-06`).

### Providers, Zero-Release Model Lifecycle, and Zero-Trust MCP v2
* Fixed `AnthropicProvider.chat()` / `chat_with_tools()` system message extraction, `GeminiProvider` `system_instruction`, `OpenAIProvider.chat_with_tools()` reasoning preservation, `AsyncOpenAIProvider`/`AsyncXAIProvider` empty-choices streaming guard, `AsyncWatsonxProvider` `get_running_loop()`, `XAIProvider` sync/async parity, `SarvamProvider` transport sensitive-value binding, and `validate_api_key` false positives.
* Added zero-release model lifecycle (`llmswap/catalog.py`) with Dec 2026 defaults (`claude-sonnet-5-6`, `gpt-6-sol`, `gpt-6.3-astra`, `gemini-3.8-flash`, `gemini-4-carbon`, `gemini-helium`, `grok-4.7`), environment overrides (`LLMSWAP_<PROVIDER>_MODEL`, `LLMSWAP_MODEL`, `LLMSWAP_REASONING_EFFORT`), logical tier aliases (`@flagship`, `@balanced`, `@fast`, `@reasoning`), regex family capability rules for future models, deprecation/sunset detection in `llmswap doctor`, and opt-in `llmswap models list | sync | check` discovery (provider `/v1/models` and optional HTTPS `models.dev/api.json` sync).
* Added portable `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `max`) translated across all 10 sync/async providers (including OpenAI Responses API opt-in, Anthropic Adaptive Thinking, Gemini `thinking_config`, Ollama `think`, and Cohere `thinking`), normalized `reasoning_content` extraction with cache preservation, and validated credential-free `provider_options` pass-through (`llmswap/capabilities.py`).
* Upgraded Pydantic `BaseModel` structured outputs (`output_type=MyModel`) to use native provider JSON Schema enforcement (OpenAI, Anthropic, Gemini, xAI, Groq, Perplexity, Ollama, Cohere) with transparent Draft 2020-12 prompt-and-retry fallback on strict-keyword rejection.
* Added pooled client reuse (`reuse_clients=True`), full sync/async `run()`/`chat()`/`stream()` parity, OpenTelemetry GenAI spans (`genai_span`), and private JSONL `AuditLogger`.
* Added 3-line composable `guard_mcp_session()` middleware and official MCP Streamable HTTP (`connect_streamable_http`) underneath `ExecutionGuard`, plus multi-revision MCP protocol negotiation.
* Added eval-verified model swapping (`run_shadow_eval` and `llmswap shadow` / `llmswap verify`).

## [5.7.0] - 2026-08-03
* Previous published PyPI release. See git history for v5.x release notes.
