# Provider and Model Support

Last audited against official provider documentation: **2026-12-24** for **LLMSwap v6.0.0**.

LLMSwap is designed so you **never have to wait for a PyPI release** when a vendor launches a new model, retires an older one, or introduces a new capability parameter.

## Zero-Release Model and Capability Lifecycle

Model selection and capability handling work in four layers:

1. **Pass-through model IDs and environment overrides (Day 0):**
   - Pass any model string directly: `LLMClient(provider="gemini", model="gemini-helium")`.
   - Override models in any environment without code changes:
     - `LLMSWAP_OPENAI_MODEL=gpt-6.3-astra`
     - `LLMSWAP_ANTHROPIC_MODEL=claude-opus-5-6`
     - `LLMSWAP_GEMINI_MODEL=gemini-helium`
     - `LLMSWAP_MODEL=openai:gpt-6-sol`
     - `LLMSWAP_REASONING_EFFORT=high` (supports `none`, `minimal`, `low`, `medium`, `high`, `max`)
2. **Logical tier aliases (stable across model generations):**
   - Target `@flagship`, `@balanced`, `@fast`, `@reasoning`, or `@latest` (for example `LLMClient(provider="openai", model="@fast")`).
   - Override any tier via env (for example `LLMSWAP_OPENAI_FAST_MODEL`) or synced catalog cache.
3. **Portable reasoning controls + validated `provider_options` pass-through:**
   - Pass `reasoning_effort="low" | "medium" | "high" | "max"` once and LLMSwap translates it to each provider's wire format (OpenAI `reasoning_effort` / Responses API `reasoning.effort`, Anthropic `thinking: {"type": "adaptive"}` + `output_config.effort`, Gemini `thinking_config`, Cohere `thinking`, Ollama `think`, Groq/xAI/Perplexity/Sarvam `reasoning_effort`).
   - Pass brand-new vendor-specific parameters immediately via `provider_options={"openai": {"use_responses_api": True}, "anthropic": {...}}`. Credential keys inside `provider_options` are rejected.
4. **Opt-in live discovery and deprecation alerts (zero surprise network calls):**
   - Importing or creating a client never makes background network requests.
   - Run `llmswap models sync` to query configured providers' live `/v1/models` (or Ollama `/api/tags`) and write a private `0600` cache to `~/.llmswap/catalog_cache.json`.
   - Run `llmswap models sync --remote` (or set `LLMSWAP_CATALOG_URL`) to pull an HTTPS community/enterprise JSON catalog (such as `models.dev/api.json`).
   - Run `llmswap models check` or `llmswap doctor` to flag deprecated or retired models with exact replacements.

## Provider Defaults (Audited 2026-12-24)

| Provider | Default model | Tier aliases (`@flagship` / `@fast`) | Notes |
| --- | --- | --- | --- |
| Anthropic | `claude-sonnet-5-6` | `claude-opus-5-6` / `claude-haiku-5-5` | Dateless IDs, adaptive thinking, tools |
| OpenAI | `gpt-6-sol` | `gpt-6.3-astra` / `gpt-6-luna` | Chat Completions and Responses API, tools |
| Google Gemini | `gemini-3.8-flash` | `gemini-4-carbon` / `gemini-helium` | `google-genai` SDK, thinking levels, tools |
| xAI | `grok-4.7` | `grok-4.7` / `grok-4.6` | 500K context, reasoning, tools |
| Groq | `openai/gpt-oss-120b` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | Ultra-fast LPU inference, tools |
| Cohere | `command-a-plus-05-2026` | `command-a-plus-05-2026` / `command-a-03-2025` | Chat V2, thinking budgets |
| Perplexity | `sonar-pro` | `sonar-deep-research` / `sonar` | Search-grounded chat, citations |
| Ollama | `qwen3.5:9b` | `qwen3.5:9b` / `qwen3.5:9b` | Local HTTP transport; pull model first |
| IBM watsonx | `ibm/granite-4-h-small` | `ibm/granite-4-h-small` | Optional `llmswap[watsonx]` extra |
| Sarvam | `sarvam-105b` | `sarvam-105b` / `sarvam-30b` | Indic-language chat and translation |

## Notable Deprecations Tracked in v6.0.0

| Model | Lifecycle status | Sunset date | Recommended replacement |
| --- | --- | --- | --- |
| `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro` | Retired | 2026-12-11 | `gpt-6-sol` / `gpt-6-luna` / `gpt-6.3-astra` |
| `o3`, `o3-pro` | Retired | 2026-12-11 | `gpt-6.3-astra` |
| `gpt-4.1`, `gpt-4.1-mini`, `gpt-4o`, `gpt-4o-mini` | Deprecated | 2027-01-14 | `gpt-6-sol` / `gpt-6-luna` |
| `gemini-4-argon` | Deprecated | 2026-12-15 | `gemini-4-carbon` |
| `gemini-2.5-pro`, `gemini-2.5-flash` | Retired | 2026-10-01 | `gemini-4-neon` / `gemini-3.8-flash` |
| `claude-3-7-sonnet-20250219`, `claude-sonnet-5` | Retired / Deprecated | 2026-02-19 | `claude-sonnet-5-6` |
| `grok-4-0709`, `grok-4.3-latest` | Deprecated | N/A | `grok-4.7` |

## Official Provider Sources

- OpenAI models: https://developers.openai.com/api/docs/models/all
- Anthropic models & deprecations: https://platform.claude.com/docs/en/about-claude/models/overview
- Google Gemini models & deprecations: https://ai.google.dev/gemini-api/docs/models
- xAI models: https://docs.x.ai/developers/models
- Groq models: https://console.groq.com/docs/models
- Cohere models: https://docs.cohere.com/v1/docs/models
- Perplexity Sonar models: https://docs.perplexity.ai/docs/sonar/models/sonar-pro
- IBM watsonx models: https://www.ibm.com/docs/en/watsonx/saas?topic=solutions-supported-foundation-models
- Ollama library: https://ollama.com/library
- Sarvam AI API: https://docs.sarvam.ai/api/getting-started/changelog
