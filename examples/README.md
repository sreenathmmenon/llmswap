# LLMSwap examples

Runnable examples for learning the SDK and validating LLMSwap as a real
customer. Run commands from the repository root with the same Python environment
where LLMSwap is installed.

## v6 Examples (Simple to Complex)

Start simple and scale all the way to enterprise zero-trust agent pipelines:

```bash
# Simple: 10-line multi-provider swap + @fast aliases + portable reasoning_effort
python3 examples/v6_simple_swap_and_reasoning.py

# Simple (Student / Hackathon): Lecture notes -> typed Pydantic StudyBrief + quiz
python3 examples/v6_student_research_assistant.py

# Simple-Intermediate: Pydantic structured triage + outbound PII redaction
python3 examples/v6_pydantic_dlp_extraction.py

# Intermediate: Multi-model Best Answer consensus + judge
python3 examples/v6_multi_model_best_answer.py

# Intermediate: Async streaming + pooled AsyncLLMSwap + OpenTelemetry + 0600 AuditLogger
python3 examples/v6_async_streaming_and_otel.py

# Complex: Eval-verified flagship -> fast/local migration gate (shadow replay)
python3 examples/v6_shadow_eval_migration.py

# Complex: OS-sandboxed MCP stdio + guard_mcp_session() + DLP + XML framing + audit log
python3 examples/v6_agentic_sandboxed_mcp_pipeline.py --offline
python3 examples/v6_agentic_sandboxed_mcp_pipeline.py

# Offline zero-API-key security proofs
python3 examples/zero_trust_mcp_demo.py
python3 examples/zero_proxy_dlp_routing_demo.py
```

### CLI Secure Routed Request

```bash
python3 examples/v6_secure_routing.py

llmswap run \
  "Triage an EU checkout outage after a payment rollout" \
  --schema examples/v6_ticket.schema.json \
  --explain-route
```

This path selects an eligible configured provider, applies the balanced outbound
data policy, validates the JSON result, and reports the route used.

```bash
python -m pip install -e ".[web]"
llmswap doctor
```

If the package is installed in the repository virtual environment, resolve its
full Python path before changing directories:

```bash
"$(pwd)/.venv/bin/python" "$(pwd)/examples/basic_usage.py"
```

## Best Answer

Create a cross-checked result from three independent same-provider drafts:

```bash
python examples/best_answer.py \
  "Which rollout plan has the lowest operational risk?"
```

Choose distinct providers and explicitly consent to sharing candidate output
with the judge provider:

```bash
python examples/best_answer.py "Compare these options" \
  --models openai:gpt-5.6 sarvam:sarvam-105b \
  --allow-cross-provider-sharing
```

The script prints the Best Answer, agreement, disagreements, cautions, usage,
and latency. Use `python examples/best_answer.py --help` for all options.

## Customer-validation mini-products

The [`customer_demos/`](customer_demos/) directory contains three small but
complete workflows with sample input data:

### Support triage

Reads a batch of support tickets, sends the batch to LLMSwap in one request,
parses the structured response, and writes a private triage report.

```bash
python examples/customer_demos/support_triage/triage.py
```

### Product-feedback analyst

Reads customer reviews and streams an analysis through `AsyncLLMClient`.

```bash
python examples/customer_demos/product_feedback/feedback_analyst.py
```

### MCP account agent

Starts a local filesystem MCP server and lets OpenAI inspect the included sample
account files using natural language tool selection.

```bash
python examples/customer_demos/mcp_account_agent/account_agent.py
```

This example requires Node.js/npm because it launches
the pinned `@modelcontextprotocol/server-filesystem@2026.7.10` package with
`npx`. Its Execution Guard policy allows only explicitly named canonical
read-only filesystem tools and denies write, edit, move, and create operations.

See [`customer_demos/README.md`](customer_demos/README.md) for each input,
output artifact, and individual run command.

## SDK basics

```bash
python examples/basic_usage.py
python examples/basic/simple_query.py
python examples/basic/provider_switching.py
python examples/basic/streaming.py  # async Anthropic streaming example
```

Other focused scripts:

- [`01_weather_api.py`](01_weather_api.py): provider tool schema for a weather function
- [`02_database_query.py`](02_database_query.py): natural-language database query pattern
- [`03_ecommerce_assistant.py`](03_ecommerce_assistant.py): product-search assistant pattern
- [`code_reviewer.py`](code_reviewer.py): file review
- [`debug_helper.py`](debug_helper.py): error analysis
- [`log_analyzer.py`](log_analyzer.py): operational log analysis
- [`provider_comparison.py`](provider_comparison.py): compare configured providers
- [`smart_cost_optimizer.py`](smart_cost_optimizer.py): measured cache-reuse example
- [`latest_models_aug_2026.py`](latest_models_aug_2026.py): audited v6 defaults
- [`gemini_3_multimodal.py`](gemini_3_multimodal.py): current Gemini text workflows (historical filename)
- [`pdf_qa_basic.py`](pdf_qa_basic.py): PDF question answering
- [`enterprise_contract_analyzer.py`](enterprise_contract_analyzer.py): contract analysis workflow

Examples make real provider calls unless their source says otherwise. Provider
billing, data handling, and rate limits apply. Use sample data rather than
sensitive production data when evaluating a new workflow.
