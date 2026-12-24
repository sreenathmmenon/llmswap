# LLMSwap compatibility contract

This file defines the public surface protected for v6. The frozen baseline was
derived directly from the repository's `v5.7.0` tag. Compatibility is an
executable contract, not a promise that every provider exposes identical native
capabilities or that retired upstream model IDs continue to work.

## Protected surface

- Root imports: `LLMClient`, `AsyncLLMClient`, `LLMResponse`, `Tool`, and the
  documented exception types.
- Existing `LLMClient` constructor parameters remain valid; new parameters are
  optional.
- Existing `AsyncLLMClient` constructor parameters and async query/stream
  methods remain valid.
- `query`, `chat`, provider switching, context-manager cleanup, and response
  `.content`, `.provider`, `.model`, and `.usage` remain available.
- The CLI keeps documented commands. A removal needs a major-version migration
  note unless the option never had a working implementation.
- Provider names come from `llmswap.provider_registry`; model availability is
  an upstream fact and can change independently.

MCP clients are imported from `llmswap.mcp`, not from the package root:

```python
from llmswap.mcp import MCPClient
```

## Required checks

Run these without live credentials:

```bash
pytest -q tests/test_backward_compatibility.py
pytest -q tests/provider_platform/test_public_compatibility.py
pytest -q tests/test_security_maintenance.py
python -m build
```

Live provider validation is a separate, opt-in matrix. It must never be faked by
merely constructing a client, and one provider's native feature must not be
advertised as universal without adapter tests.

## Change policy

Additive APIs are preferred. A genuine removal requires a migration note in
`CHANGELOG.md`, a major version when appropriate, and a test update that makes
the changed contract explicit. Security corrections may narrow unsafe behavior;
the rationale and migration must still be documented.
