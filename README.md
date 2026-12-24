# LLMSwap

[![PyPI version](https://img.shields.io/pypi/v/llmswap)](https://pypi.org/project/llmswap/)
[![PyPI downloads](https://static.pepy.tech/badge/llmswap)](https://pepy.tech/projects/llmswap)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/llmswap)](https://pypi.org/project/llmswap/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/sreenathmmenon/llmswap/blob/main/LICENSE)
[![CI](https://github.com/sreenathmmenon/llmswap/actions/workflows/ci.yml/badge.svg)](https://github.com/sreenathmmenon/llmswap/actions/workflows/ci.yml)

**One lightweight Python SDK and CLI to call, swap, compare, and secure 15+ LLM providers and MCP tools in-process, with zero proxy required.**

A lightweight, in-process alternative to heavy wrapper frameworks and external LLM proxy gateways. Build, route, stream, compare, evaluate, and secure production LLM apps and AI agents across **OpenAI (GPT-6 / GPT-5)**, **Anthropic (Claude 5)**, **Google Gemini (3.8 / 4)**, **xAI (Grok 4.7)**, **Groq**, **Cohere**, **Perplexity**, **Ollama (local LLMs)**, **IBM watsonx**, **Sarvam**, **DeepSeek**, **OpenRouter**, **Mistral**, **Together**, **Fireworks**, and custom OpenAI-compatible servers (**vLLM**, **LiteLLM Proxy**) through one unified sync and async Python SDK and CLI.

Get automatic provider fallback, zero-release model aliases (`@flagship`, `@fast`, `@reasoning`), native Pydantic structured outputs, tool calling, portable `reasoning_effort`, multi-model **Best Answer** (LLM-as-a-Judge consensus), a local **Arena UI** (`llmswap web`), eval-verified **shadow model swaps** (`llmswap shadow`), OpenTelemetry GenAI spans, an outbound secret/PII **DLP firewall**, and **OS-sandboxed fail-closed MCP tool authorization** without deploying a proxy server.

100% open-source (MIT) and BYOK. Only 5 core dependencies. Zero background telemetry, zero third-party relay, zero vendor lock-in. SLSA Build Level 3 provenance and CycloneDX SBOM on every release.

## How LLMSwap Compares

| Capability | LLMSwap | Raw Vendor SDKs | LiteLLM | Hosted Gateways |
| - | - | - | - | - |
| Footprint & setup | 5 core deps, in-process, zero proxy, BYOK | Install and maintain every vendor SDK separately | Heavy monolithic package or separate proxy server | External proxy / SaaS network hop |
| Multi-provider swap, fallback & compare | 15+ providers, auto-fallback, `@flagship`/`@fast` aliases, `llmswap best`, local Arena | Manual rewrites per vendor | Broad provider routing (no built-in Best Answer or local Arena) | Proxy-level routing |
| Structured outputs, streaming & reasoning | Native Pydantic JSON Schema, portable `reasoning_effort`, streaming, prompt caching, Day-0 `provider_options` | Vendor-specific params per SDK | Unified params (varies by provider) | Pass-through or gateway transforms |
| In-process DLP & SSRF security | Mandatory outbound secret/PII `DataPolicy` firewall, immutable env floor, DNS-pinned SSRF/IMDS guard | None built in | Guardrails via proxy or enterprise add-ons | Enforced at external proxy hop |
| MCP authorization, evals & telemetry | 3-line `guard_mcp_session()`, Seatbelt/Bubblewrap OS sandbox, `llmswap shadow` parity evals, OpenTelemetry GenAI spans | None built in | Proxy MCP gateway (no in-process OS stdio sandbox) | Gateway-side only |

## Lean Installation

Core installation pulls only 5 runtime dependencies (`httpx`, `pydantic`, `PyYAML`, `python-dotenv`, `jsonschema`):

```bash
pip install llmswap
```

Install optional vendor SDKs or integrations only when needed:

```bash
pip install "llmswap[openai]"
pip install "llmswap[anthropic]"
pip install "llmswap[gemini]"
pip install "llmswap[groq]"
pip install "llmswap[cohere]"
pip install "llmswap[watsonx]"
pip install "llmswap[mcp]"        # Official MCP Python SDK (Streamable HTTP + ClientSession)
pip install "llmswap[otel]"       # OpenTelemetry GenAI semantic spans
pip install "llmswap[keyring]"    # OS Keyring credential backend
pip install "llmswap[web]"        # Optional local comparison Arena UI (never imported by core)
pip install "llmswap[all]"        # Every optional provider and integration
```

Requires Python 3.11 or newer.

## Quick Start

### 1. Swap Providers, Logical Aliases, and Portable Reasoning

Use one interface across providers, swap with logical tier aliases (`@flagship`, `@balanced`, `@fast`, `@reasoning`) or env overrides (`LLMSWAP_OPENAI_MODEL`, `LLMSWAP_MODEL`, `LLMSWAP_REASONING_EFFORT`), and pass portable `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `max`) plus day-0 `provider_options`:

```python
from llmswap import LLMClient

client = LLMClient(provider="openai", model="@flagship")
res = client.query("Explain CAP theorem in 3 bullets.", reasoning_effort="medium")
client.set_provider("anthropic", model="@fast")
res2 = client.query("Summarize the trade-off in one sentence.")
```

Full async parity is included via `AsyncLLMClient` and `AsyncLLMSwap`.

### 2. Pydantic Structured Outputs + Outbound DLP Firewall

Enforce native provider JSON Schema validation (with automatic prompt-and-retry fallback) while blocking or redacting secrets and PII before any bytes leave your process:

```python
from pydantic import BaseModel, Field
from llmswap import LLMSwap

class IncidentSummary(BaseModel):
    severity: str = Field(pattern="^(sev1|sev2|sev3)$")
    affected_services: int = Field(ge=0)
    summary: str

with LLMSwap(profile="balanced", data_policy="redact", reuse_clients=True) as swap:
    result = swap.run(
        "Checkout latency spiked for 3 services; contact alice@example.com",
        output_type=IncidentSummary,
    )
    report: IncidentSummary = result.data
    print(report.severity, result.provider, result.policy["action"])
```

### 3. Compare Models: Best Answer, Local Arena, and Shadow Evals

Synthesize cross-checked answers across multiple models, compare them interactively in a local-only browser Arena, or prove parity on your own JSONL dataset before swapping production models:

```bash
# Multi-model cross-checked synthesis with agreement, disagreements, and cautions
llmswap best "Compare Postgres vs DynamoDB for multi-tenant SaaS"

# Launch the optional loopback-only comparison UI (requires pip install "llmswap[web]")
llmswap web

# Prove schema and semantic parity before migrating to a faster or local model
llmswap shadow \
  --baseline openai:gpt-6-sol \
  --candidate ollama:qwen3.5:9b \
  --dataset evals/triage_samples.jsonl \
  --min-parity 0.90 \
  --format json
```

### 4. Zero-Trust MCP in 3 Lines + OS-Sandboxed Stdio

Wrap any official MCP Python SDK (`mcp.ClientSession`), PydanticAI, or OpenAI Agents SDK session with deny-first canonical `server:tool` policy, SHA-256 definition/argument binding, replay protection, and outbound DLP:

```python
from llmswap import DataPolicy, RuleBasedExecutionPolicy, guard_mcp_session

policy = RuleBasedExecutionPolicy(
    allow=frozenset({"repo:read_file"}),
    deny=frozenset({"repo:delete_file"}),
)
guarded = guard_mcp_session(
    mcp_session,
    server_name="repo",
    policy=policy,
    data_policy=DataPolicy("redact"),
)
tools = await guarded.list_tools()
result = await guarded.call_tool("read_file", {"path": "README.md"})
```

Run local MCP stdio servers inside an OS sandbox (macOS Seatbelt `sandbox-exec` or Linux Bubblewrap `bwrap`) with ephemeral `0700` `HOME` isolation and default-deny networking:

```python
from llmswap.mcp import MCPClient, SandboxPolicy

client = MCPClient()
client.connect_stdio(
    ["python3", "my_mcp_server.py"],
    sandbox=SandboxPolicy(mode="auto", ephemeral_home=True, allow_network=False),
)
```

### 5. Offline Zero-Trust Proof Demos (Zero API Keys Needed)

Run both self-contained demos locally with no network calls or credentials:

```bash
python3 examples/zero_trust_mcp_demo.py
python3 examples/zero_proxy_dlp_routing_demo.py
```

## Real-World Use Cases & Runnable Examples

Every example below is shipped in [`examples/`](https://github.com/sreenathmmenon/llmswap/tree/main/examples) and verified against LLMSwap v6:

### Who Uses LLMSwap (And Why)

* **Everyday Users & Indie Builders (Multi-Model Decision Council):** Stop copy-pasting prompts across 4 browser tabs. Use `llmswap best` or the loopback-only local Arena (`llmswap web`) to compare OpenAI, Anthropic, Gemini, Sarvam, or Ollama side-by-side and get one cross-checked answer highlighting agreement, disagreements, and cautions.
* **Students, Researchers & Hackathon Teams (Zero-Rewrite Prototyping):** Build on free local Ollama or `@fast` models at 2 AM, switch providers in one line when API credits run out, and extract structured study briefs, paper summaries, or hackathon demos as typed Pydantic models with zero vendor lock-in.
* **Backend & AI Engineers (Production Apps + Cost Migration):** Ship unified sync/async SDK calls, streaming, automatic provider fallback, portable `reasoning_effort`, and OpenTelemetry GenAI spans, then use `llmswap shadow` on real samples to prove a 5x cheaper or local model matches flagship quality before swapping production traffic.
* **Companies & Security Teams (Zero-Proxy Compliant AI Agents):** Pass security review without deploying or maintaining an external gateway proxy cluster. Enforce outbound secret/PII DLP (`LLMSWAP_MIN_DATA_POLICY`), route regulated data to local Ollama (`profile="private"`), wrap MCP agents in 3 lines (`guard_mcp_session()`), run local MCP servers inside OS sandboxes (Seatbelt/Bubblewrap), and record secret-free `0600` JSONL audit trails.

### Examples: Simple to Complex

| Level | Persona / Story | Example | What It Demonstrates |
| - | - | - | - |
| Simple | Developer / User | [v6_simple_swap_and_reasoning.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_simple_swap_and_reasoning.py) | 10-line multi-provider swap (`@fast`), portable `reasoning_effort`, normalized token usage |
| Simple | Student / Hackathon | [v6_student_research_assistant.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_student_research_assistant.py) | Zero-rewrite lecture/paper analyzer returning typed Pydantic `StudyBrief` + quiz |
| Simple-Int | Developer / Startup | [v6_pydantic_dlp_extraction.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_pydantic_dlp_extraction.py) | Native Pydantic `BaseModel` support triage with automatic outbound PII redaction |
| Intermediate | User / Architect | [v6_multi_model_best_answer.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_multi_model_best_answer.py) | Parallel multi-provider consensus + anonymized judge (`synthesize_best_answer`) |
| Intermediate | Backend Engineer | [v6_async_streaming_and_otel.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_async_streaming_and_otel.py) | `AsyncLLMClient` streaming, pooled `AsyncLLMSwap`, OpenTelemetry `genai_span`, `0600` `AuditLogger` |
| Complex | AI Platform Team | [v6_shadow_eval_migration.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_shadow_eval_migration.py) | Automated baseline vs candidate shadow replay gating model swaps on schema and parity |
| Complex | Enterprise Security | [v6_agentic_sandboxed_mcp_pipeline.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/v6_agentic_sandboxed_mcp_pipeline.py) | Live OS-sandboxed MCP stdio + `guard_mcp_session()` + DLP + nonce-tagged XML framing + audit log (`--offline` supported) |
| Offline Proof | Security Review | [zero_trust_mcp_demo.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/zero_trust_mcp_demo.py), [zero_proxy_dlp_routing_demo.py](https://github.com/sreenathmmenon/llmswap/blob/main/examples/zero_proxy_dlp_routing_demo.py) | Self-contained zero-API-key security proofs for prompt-injection defense, DLP, and local routing |

## Supported Providers (15+ Built In)

### Native Providers (10)

| Provider | Default Model | Auth Environment Variable | Install / Transport |
| - | - | - | - |
| `openai` | `gpt-6-sol` | `OPENAI_API_KEY` | `llmswap[openai]` (tools, reasoning, structured) |
| `anthropic` | `claude-sonnet-5-6` | `ANTHROPIC_API_KEY` | `llmswap[anthropic]` (tools, adaptive thinking, structured) |
| `gemini` | `gemini-3.8-flash` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | `llmswap[gemini]` (tools, thinking config, structured) |
| `xai` | `grok-4.7` | `XAI_API_KEY` | Built-in `httpx` (tools, reasoning, structured) |
| `groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` | `llmswap[groq]` (tools, reasoning, structured) |
| `cohere` | `command-a-plus-05-2026` | `COHERE_API_KEY` | `llmswap[cohere]` (reasoning, structured) |
| `perplexity` | `sonar-pro` | `PERPLEXITY_API_KEY` | Built-in `httpx` (reasoning, citations) |
| `ollama` | `qwen3.5:9b` | None (local loopback) | Built-in `httpx` (local privacy, `think`, structured) |
| `watsonx` | `ibm/granite-4-h-small` | `WATSONX_API_KEY` + `WATSONX_PROJECT_ID` | `llmswap[watsonx]` |
| `sarvam` | `sarvam-105b` | `SARVAM_API_KEY` | Built-in `httpx` (reasoning, structured) |

### Built-In OpenAI-Compatible Presets (5) & Custom Endpoints

Use built-in immutable presets (`get_openai_compatible_preset`) over LLMSwap's hardened `httpx` transport with zero extra vendor SDKs:

| Preset | Endpoint | Models Discovery |
| - | - | - |
| `deepseek` | `https://api.deepseek.com` | `/v1/models` |
| `openrouter` | `https://openrouter.ai` | `/api/v1/models` |
| `mistral` | `https://api.mistral.ai` | `/v1/models` |
| `together` | `https://api.together.xyz` | `/v1/models` |
| `fireworks` | `https://api.fireworks.ai` | `/inference/v1/models` |

Connect any self-hosted or third-party OpenAI-compatible server (such as vLLM or LiteLLM Proxy) using `custom_openai_compatible_preset(...)`.

### Zero-Release Model Lifecycle

Keep models fresh without waiting for package upgrades:
* Override models or reasoning effort at runtime via `LLMSWAP_<PROVIDER>_MODEL`, `LLMSWAP_MODEL`, `LLMSWAP_REASONING_EFFORT`, or logical aliases (`@flagship`, `@balanced`, `@fast`, `@reasoning`).
* Run opt-in `llmswap models sync` (or `llmswap models sync --remote` for HTTPS catalogs such as `models.dev`) to refresh `~/.llmswap/catalog_cache.json`.
* Run `llmswap models check` or `llmswap doctor` to catch deprecated or retiring models with exact replacements.

## In-Process Security & Observability

LLMSwap treats security as a built-in default rather than a separate proxy deployment:

* **Outbound DLP Firewall (`DataPolicy`):** Blocks or redacts API keys, cloud/VCS/payment tokens, JWTs, private keys, and PII across prompts, messages, schemas, and MCP arguments, with an immutable `LLMSWAP_MIN_DATA_POLICY` environment floor.
* **Zero-Trust MCP v2:** Canonical `server:tool` deny-first policies, SHA-256 definition and argument binding, atomic consume-before-dispatch replay protection, nonce-tagged XML framing for tool outputs, OS-sandboxed stdio (`SandboxPolicy`), and SSRF-protected Streamable HTTP (`connect_streamable_http`).
* **Hardened Transport & Storage:** DNS-pinned `httpx` transport blocking cloud metadata and unsafe IPv4/IPv6 destinations, loopback-only Arena bootstrap auth, OpenTelemetry GenAI semantic spans (`llmswap[otel]`), and secret-free `0600` JSONL audit logs (`AuditLogger`).

For full threat-model specifications, blocked CIDR ranges, private file-handling guarantees, JSON Schema validation bounds, and vulnerability reporting, see [SECURITY.md](https://github.com/sreenathmmenon/llmswap/blob/main/SECURITY.md).

## CLI Commands

| Command | Purpose |
| - | - |
| `llmswap run` | Policy-routed, DLP-protected single run with optional JSON Schema |
| `llmswap ask` | Direct DLP-protected question |
| `llmswap chat` | Interactive provider-native chat with DLP enforcement |
| `llmswap best` | Cross-checked multi-model answer synthesis |
| `llmswap web` | Launch optional loopback-only local Arena UI (`llmswap[web]`) |
| `llmswap shadow` (`verify`) | Replay dataset on baseline vs candidate model to prove swap parity |
| `llmswap mcp` | Natural-language MCP client guarded by `ExecutionGuard` and `DataPolicy` |
| `llmswap providers` | Secret-free provider readiness and verification |
| `llmswap models` | List known models, opt-in live discovery (`sync`), and deprecation audit (`check`) |
| `llmswap doctor` | Installation, environment, deprecation, and configuration diagnostics |
| `llmswap config` | Manage `~/.llmswap/config.yaml` with full-tree secret rejection |

## Claim Ledger (Verified by Executable Tests)

Every security and runtime capability listed in this README is backed by automated tests in `tests/`:

* Outbound `DataPolicy`, AST-aware structured redaction, and immutable `LLMSWAP_MIN_DATA_POLICY` floor: `tests/test_zero_trust_security_lockdown.py`
* Unified IPv6, 6to4, NAT64, and cloud IMDS SSRF protection across transport and MCP: `tests/test_zero_trust_security_lockdown.py`, `tests/provider_platform/test_transport_security.py`
* Live OS Seatbelt sandbox containment, Bubblewrap builder, 3-line `guard_mcp_session()`, and Streamable HTTP SSRF blocking: `tests/test_stage5_zero_trust_mcp_v2.py`
* Hardened provider transport, provider bug fixes, Pydantic `BaseModel` structured outputs, client pooling, OpenTelemetry GenAI spans, and private `0600` JSONL audit logs: `tests/test_stage4_platform_and_sdk.py`
* Zero-release model catalog, env overrides, `@flagship`/`@fast` aliases, portable `reasoning_effort`, native JSON schema enforcement + fallback, `reasoning_content` extraction, core/web decoupling, and opt-in `llmswap models sync`/`check`: `tests/test_future_proof_catalog_and_capabilities.py`
* Eval-verified model swapping (`run_shadow_eval` and `llmswap shadow`/`verify`) and runnable proof demos: `tests/test_stage6_eval_and_claims.py`

## License

MIT License. See [LICENSE](https://github.com/sreenathmmenon/llmswap/blob/main/LICENSE).
