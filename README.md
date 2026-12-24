# LLMSwap

**The Zero-Trust, In-Process LLM and MCP Policy Runtime for Python (No Proxy Required).**

Enforce outbound secret and PII DLP, deterministic capability and privacy routing, OS-sandboxed fail-closed MCP tool authorization, Pydantic structured outputs, OpenTelemetry GenAI telemetry, and eval-verified model swapping directly inside your Python application or agent.

100% open-source (MIT). No third-party proxy, no hidden background journals, no vendor lock-in.

## Why LLMSwap v6.0.0

Most LLM tools make you choose between a thin syntax wrapper with zero security controls or deploying and operating a separate network proxy cluster. LLMSwap enforces security, routing, and verification directly in-process:

1. **Mandatory Outbound DLP Firewall (`DataPolicy`):** Blocks or redacts API keys, AWS/GitHub/GitLab/Slack/Stripe/HuggingFace tokens, JWTs, private keys, and JSON key-value secrets before prompts, messages, schemas, or MCP arguments cross a network boundary. Supports an immutable `LLMSWAP_MIN_DATA_POLICY` environment floor that cannot be downgraded by callers.
2. **Zero-Trust MCP v2 (`ExecutionGuard` + OS Sandbox + 3-Line Middleware):**
   * Wrap any official MCP Python SDK (`mcp.ClientSession`), PydanticAI, or OpenAI Agents SDK session in 3 lines with `guard_mcp_session(...)`.
   * Deny-first canonical `server:tool` policy, SHA-256 definition and argument binding, atomic consume-before-dispatch replay protection, mutating-tool approval gate, and randomized nonce-tagged XML framing (`<untrusted_tool_output_...>`) for indirect prompt-injection containment.
   * Pluggable OS sandboxing (`SandboxPolicy`) for local MCP stdio servers using macOS Seatbelt (`sandbox-exec`) or Linux Bubblewrap (`bwrap`), with ephemeral `0700` `HOME` isolation and default-deny outbound networking.
   * Official MCP Streamable HTTP (`connect_streamable_http`) behind unified SSRF/IPv6/cloud-IMDS protection.
3. **Hardened Unified Transport Plane:** DNS-pinned HTTP transport (`httpx`) with `follow_redirects=False`, `trust_env=False`, bounded stream/response byte limits, and unconditional blocking of cloud metadata endpoints (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `2002:a9fe:a9fe::`, `64:ff9b::169.254.169.254`, `100.100.100.200`, `192.0.0.192`) even when private networks are opted in.
4. **Modern 2026 Python SDK (Full Sync and Async Parity):**
   * First-class Pydantic `BaseModel` structured outputs (`output_type=MyModel`) using native provider JSON Schema enforcement (OpenAI, Anthropic, Gemini, xAI, Groq, Perplexity, Ollama, Cohere) with automatic prompt-and-retry Draft 2020-12 fallback.
   * Portable `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `max`) translated across providers (OpenAI Chat Completions and Responses API, Anthropic Adaptive Thinking, Gemini `thinking_config`, Ollama `think`, Cohere `thinking`), normalized `reasoning_content` extraction, and validated `provider_options` pass-through so new vendor parameters work on Day 0.
   * Pooled client lifecycle (`with LLMSwap(reuse_clients=True) as swap:` and `async with AsyncLLMSwap(reuse_clients=True) as swap:`), `run()`, `chat()`, `stream()`, prompt caching options, and normalized token usage.
   * OpenTelemetry GenAI semantic spans (`llmswap[otel]`) and secret-free `0600` `O_NOFOLLOW` JSONL audit logs (`AuditLogger`).
5. **Zero-Release Model Lifecycle and Opt-In Discovery (`llmswap models`):**
   * Swap models or reasoning effort via environment variables (`LLMSWAP_OPENAI_MODEL`, `LLMSWAP_MODEL`, `LLMSWAP_REASONING_EFFORT`) or logical tier aliases (`@flagship`, `@balanced`, `@fast`, `@reasoning`) without code edits or package upgrades.
   * Run opt-in `llmswap models sync` (and optional `--remote` for HTTPS catalogs such as `models.dev/api.json`) to refresh `~/.llmswap/catalog_cache.json` (`0600`), and `llmswap models check` / `llmswap doctor` to catch deprecated or retiring models with exact replacements.
   * Zero background network calls on import or client initialization.
6. **Eval-Verified Model Swapping (`llmswap shadow` / `llmswap verify`):** Replay a JSONL dataset against a baseline model and a cheaper or local candidate model under `DataPolicy` enforcement to prove schema and semantic parity before swapping production traffic.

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
pip install "llmswap[mcp]"        # Official MCP Python SDK (Streamable HTTP + ClientSession)
pip install "llmswap[otel]"       # OpenTelemetry GenAI spans
pip install "llmswap[keyring]"    # OS Keyring credential_ref backend
pip install "llmswap[web]"        # Optional local comparison UI (never imported by core)
pip install "llmswap[all]"        # Every optional provider and integration
```

Requires Python 3.11 or newer.

## Quick Start

### 1. Policy-Routed Pydantic Structured Outputs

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

### 2. Zero-Trust MCP in 3 Lines (`guard_mcp_session`)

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

### 3. OS-Sandboxed Local MCP Subprocess

```python
from llmswap.mcp import MCPClient, SandboxPolicy

client = MCPClient()
client.connect_stdio(
    ["python3", "my_mcp_server.py"],
    sandbox=SandboxPolicy(mode="auto", ephemeral_home=True, allow_network=False),
)
```

### 4. Eval-Verified Model Swapping (CLI and Python)

```bash
llmswap shadow \
  --baseline openai:gpt-6-sol \
  --candidate ollama:qwen3.5:9b \
  --dataset evals/triage_samples.jsonl \
  --min-parity 0.90 \
  --format json
```

### 5. Offline Zero-Trust Proof Demos (Zero API Keys Needed)

```bash
python3 examples/zero_trust_mcp_demo.py
python3 examples/zero_proxy_dlp_routing_demo.py
```

## CLI Commands

| Command | Purpose |
| - | - |
| `llmswap run` | Policy-routed, DLP-protected single run with optional JSON Schema |
| `llmswap ask` | Direct DLP-protected question |
| `llmswap chat` | Interactive provider-native chat with DLP enforcement |
| `llmswap best` | Cross-checked multi-model answer synthesis |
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

MIT License. See [LICENSE](LICENSE).
