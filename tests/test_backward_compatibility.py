"""Public compatibility baseline derived from the repository's v5.7.0 tag.

Provenance: ``git show v5.7.0:llmswap/{__init__,client,async_client,app}.py``
and ``git show v5.7.0:llmswap/mcp/__init__.py``. This test is intentionally
credential-free and freezes API shape, not upstream model availability.
"""

import inspect
import subprocess
import sys
from pathlib import Path

import llmswap
import llmswap.mcp as mcp
from llmswap import AsyncLLMClient, LLMClient, LLMResponse

ROOT = Path(__file__).resolve().parents[1]

V57_ROOT_EXPORTS = {
    "LLMClient",
    "AsyncLLMClient",
    "LLMResponse",
    "BestAnswerResult",
    "CandidateAnswer",
    "ModelTarget",
    "synthesize_best_answer",
    "InMemoryCache",
    "LLMSwapError",
    "ProviderError",
    "ConfigurationError",
    "AllProvidersFailedError",
    "BestAnswerError",
    "CrossProviderSharingError",
    "Tool",
    "ToolCall",
    "EnhancedResponse",
}
V6_MCP_EXPORTS = {
    "MCPClient",
    "MCPError",
    "MCPConnectionError",
    "MCPTimeoutError",
    "MCPAuthenticationError",
    "MCPTransportError",
    "MCPServerError",
    "MCPToolExecutionError",
    "MCPProtocolError",
}
V57_SYNC_DEFAULTS = {
    "provider": "auto",
    "model": None,
    "api_key": None,
    "fallback": True,
    "cache_enabled": False,
    "cache_ttl": 3600,
    "cache_max_size_mb": 100,
    "analytics_enabled": False,
    "workspace_enabled": False,
}
V57_ASYNC_DEFAULTS = {
    "provider": "auto",
    "model": None,
    "api_key": None,
    "fallback": True,
    "log_file": None,
    "log_level": "info",
    "cache_enabled": False,
    "cache_ttl": 3600,
    "cache_max_size_mb": 100,
    "workspace_enabled": False,
}
V57_SYNC_METHODS = {
    "query",
    "set_provider",
    "get_current_provider",
    "get_current_model",
    "is_provider_available",
    "get_available_providers",
    "list_available_providers",
    "clear_cache",
    "invalidate_cache",
    "get_cache_stats",
    "start_chat_session",
    "end_chat_session",
    "is_chat_session_active",
    "get_chat_session_info",
    "get_session_cost",
    "get_session_tokens",
    "switch_provider_safe",
    "chat",
    "best_answer",
    "get_usage_stats",
    "get_cost_breakdown",
    "get_provider_comparison",
    "get_pricing_trends",
    "export_analytics",
    "add_mcp_server",
    "list_mcp_servers",
    "list_mcp_tools",
    "remove_mcp_server",
    "format_tool_results",
}
V57_ASYNC_METHODS = {
    "query",
    "stream",
    "get_current_provider",
    "set_provider",
    "is_provider_available",
    "list_available_providers",
    "clear_cache",
    "invalidate_cache",
    "get_cache_stats",
}
V6_CLI_COMMANDS = (
    "run",
    "ask",
    "best",
    "chat",
    "config",
    "providers",
    "doctor",
    "web",
    "mcp",
    "shadow",
    "verify",
)


def _defaults(cls):
    return {
        name: parameter.default
        for name, parameter in inspect.signature(cls).parameters.items()
    }


def test_v57_root_and_mcp_submodule_exports_remain_importable():
    assert not (V57_ROOT_EXPORTS - set(dir(llmswap)))
    assert not (V6_MCP_EXPORTS - set(dir(mcp)))


def test_v57_sync_and_async_constructor_defaults_are_frozen():
    sync = _defaults(LLMClient)
    async_ = _defaults(AsyncLLMClient)
    assert {name: sync[name] for name in V57_SYNC_DEFAULTS} == V57_SYNC_DEFAULTS
    assert {name: async_[name] for name in V57_ASYNC_DEFAULTS} == V57_ASYNC_DEFAULTS


def test_v57_sync_and_async_methods_remain_callable():
    assert not {
        name
        for name in V57_SYNC_METHODS
        if not callable(getattr(LLMClient, name, None))
    }
    assert not {
        name
        for name in V57_ASYNC_METHODS
        if not callable(getattr(AsyncLLMClient, name, None))
    }


def test_v57_response_fields_remain_available():
    response = LLMResponse(
        content="answer",
        provider="openai",
        model="test-model",
        usage={"total_tokens": 3},
    )
    assert (response.content, response.provider, response.model) == (
        "answer",
        "openai",
        "test-model",
    )
    assert response.usage["total_tokens"] == 3


def test_v57_cli_commands_are_present_and_help_exits_successfully():
    top = subprocess.run(
        [sys.executable, "-m", "llmswap", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert top.returncode == 0
    for command in V6_CLI_COMMANDS:
        assert command in top.stdout
        help_result = subprocess.run(
            [sys.executable, "-m", "llmswap", command, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert help_result.returncode == 0, (command, help_result.stderr)
        assert "usage:" in help_result.stdout.lower()


def test_documented_basic_examples_exist():
    for relative in (
        "examples/basic/simple_query.py",
        "examples/basic/provider_switching.py",
        "examples/basic/streaming.py",
    ):
        assert (ROOT / relative).is_file()
