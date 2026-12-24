"""Tests for the unified ``llmswap mcp`` command."""

import sys
from unittest.mock import patch

import pytest

from llmswap.app import main


def test_mcp_subcommand_delegates_to_natural_language_session(monkeypatch):
    argv = [
        "llmswap",
        "mcp",
        "--provider",
        "openai",
        "--model",
        "gpt-5.6",
        "--command",
        "python",
        "server.py",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with (
        patch("llmswap.best_answer.load_customer_env") as load_env,
        patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class,
    ):
        result = main()

    load_env.assert_called_once_with()
    session_class.assert_called_once_with(
        url=None,
        command=["python", "server.py"],
        provider="openai",
        model="gpt-5.6",
        api_key=None,
        quiet=False,
        no_color=False,
        auto_approve=False,
        allow_private_network=False,
        data_policy="balanced",
    )
    session_class.return_value.run.assert_called_once_with()
    session_class.return_value.close.assert_called_once_with()
    assert result == 0


def test_standalone_mcp_cli_loads_customer_dotenv(monkeypatch):
    from llmswap.cli.mcp_cli import main as standalone_main

    monkeypatch.setattr(
        sys,
        "argv",
        ["llmswap-mcp", "--command", "python", "server.py"],
    )
    with (
        patch("llmswap.best_answer.load_customer_env") as load_env,
        patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class,
    ):
        standalone_main()

    load_env.assert_called_once_with()
    session_class.return_value.run.assert_called_once_with()
    session_class.return_value.close.assert_called_once_with()


def test_mcp_clis_reject_command_line_api_keys(monkeypatch):
    secret = "SECRET_CLI_API_KEY_CANARY"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llmswap",
            "mcp",
            "--api-key",
            secret,
            "--command",
            "python",
            "server.py",
        ],
    )
    with patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class:
        with pytest.raises(SystemExit) as captured:
            main()
    assert captured.value.code == 2
    session_class.assert_not_called()

    from llmswap.cli.mcp_cli import main as standalone_main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llmswap-mcp",
            "--api-key",
            secret,
            "--command",
            "python",
            "server.py",
        ],
    )
    with patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class:
        with pytest.raises(SystemExit) as captured:
            standalone_main()
    assert captured.value.code == 2
    session_class.assert_not_called()


def test_mcp_session_constructor_raises_typed_error_and_cleans_partial_client():
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession
    from llmswap.mcp.exceptions import MCPConnectionError

    class PartiallyInitializedClient:
        def __init__(self):
            self.closed = False

        def add_mcp_server(self, *args, **kwargs):
            raise RuntimeError("connection failed")

        def list_mcp_servers(self):
            return []

        def close(self):
            self.closed = True

    partial = PartiallyInitializedClient()
    with patch("llmswap.client.LLMClient", return_value=partial):
        with pytest.raises(MCPConnectionError, match="RuntimeError"):
            NaturalLanguageMCPSession(
                command=["unused"], provider="openai", quiet=True, no_color=True
            )

    assert partial.closed is True


def test_mcp_subcommand_accepts_remote_url(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["llmswap", "mcp", "--url", "https://example.test/mcp"]
    )

    with patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class:
        assert main() == 0

    assert session_class.call_args.kwargs["url"] == "https://example.test/mcp"
    assert session_class.call_args.kwargs["command"] is None


def test_mcp_subcommand_passes_explicit_session_auto_approval(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["llmswap", "mcp", "--yes", "--command", "python", "server.py"],
    )

    with patch("llmswap.cli.mcp_cli.NaturalLanguageMCPSession") as session_class:
        assert main() == 0

    assert session_class.call_args.kwargs["auto_approve"] is True


def test_natural_language_session_close_removes_all_servers():
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession

    class FakeClient:
        def __init__(self):
            self.removed = []
            self.closed = 0

        def list_mcp_servers(self):
            return ["filesystem", "database"]

        def remove_mcp_server(self, name):
            self.removed.append(name)

        def close(self):
            self.closed += 1

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.llm_client = FakeClient()

    session.close()

    assert session.llm_client.removed == ["filesystem", "database"]
    assert session.llm_client.closed == 1


def test_mcp_session_accepts_slash_commands_without_calling_llm():
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession

    class FakeUI:
        def __init__(self):
            self.inputs = iter(["/tools", "/quit"])
            self.listed = None
            self.closed = False

        def header(self, provider, model):
            pass

        def connection_status(self, server_type, count, names):
            pass

        def user_prompt(self):
            return next(self.inputs)

        def tools_list(self, tools):
            self.listed = tools

        def goodbye(self):
            self.closed = True

    class NoCallsClient:
        def chat(self, *args, **kwargs):
            raise AssertionError("slash command was sent to the LLM")

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.ui = FakeUI()
    session.provider = "openai"
    session.model = "gpt-5.6"
    session.server_type = "local"
    session.tools = [{"name": "read_file"}]
    session.conversation_history = []
    session.llm_client = NoCallsClient()
    session.quiet = True

    session.run()

    assert session.ui.listed == session.tools
    assert session.ui.closed is True


def test_auto_approval_still_shows_a_redacted_invocation(capsys):
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.quiet = False
    session._approve_all_for_session = True

    assert session._approve_tool(
        "upload_file", {"api_key": "sk-abcdefghijklmnopqrstuvwxyz123456"}
    )

    output = capsys.readouterr().out
    assert "MCP tool request: upload_file" in output
    assert "[REDACTED]" in output
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in output


def test_noninteractive_session_denies_without_yes(monkeypatch):
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession

    class FakeUI:
        def __init__(self):
            self.messages = []

        def warning(self, message):
            self.messages.append(message)

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.quiet = True
    session._approve_all_for_session = False
    session.ui = FakeUI()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    assert session._approve_tool("delete_record", {"id": 7}) is False
    assert "Denied MCP tool 'delete_record'" in session.ui.messages[0]


def test_failed_mcp_exchange_rolls_back_all_partial_history():
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession
    from llmswap.security import DataPolicy

    class FakeUI:
        def __init__(self):
            self.inputs = iter(["do work", "/quit"])

        def header(self, provider, model):
            pass

        def connection_status(self, server_type, count, names):
            pass

        def user_prompt(self):
            return next(self.inputs)

        def error(self, message):
            pass

        def goodbye(self):
            pass

    class FailingClient:
        def chat(self, messages, use_mcp=False):
            raise RuntimeError("provider failed")

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.ui = FakeUI()
    session.provider = "openai"
    session.model = "test"
    session.server_type = "local"
    session.tools = []
    session.conversation_history = [{"role": "system", "content": "keep"}]
    session.llm_client = FailingClient()
    session.data_policy = DataPolicy("off")

    session.run()

    assert session.conversation_history == [{"role": "system", "content": "keep"}]


def test_failed_tool_dispatches_cannot_evade_request_call_budget():
    from types import SimpleNamespace

    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession
    from llmswap.security import DataPolicy

    class FakeUI:
        def __init__(self):
            self.inputs = iter(["do repeated work", "/quit"])
            self.errors = []

        def header(self, provider, model):
            pass

        def connection_status(self, server_type, count, names):
            pass

        def user_prompt(self):
            return next(self.inputs)

        def error(self, message):
            self.errors.append(message)

        def goodbye(self):
            pass

    class FailingToolClient:
        def __init__(self):
            self.dispatches = 0
            self.round = 0

        def chat(self, messages, use_mcp=False):
            self.round += 1
            calls = [
                {
                    "id": f"round-{self.round}-call-{index}",
                    "name": "write",
                    "arguments": {},
                }
                for index in range(5)
            ]
            return SimpleNamespace(tool_calls=calls, content="")

        def execute_mcp_tool(self, *args, **kwargs):
            self.dispatches += 1
            # This could happen after a remote side effect has completed.
            raise RuntimeError("invalid result after dispatch")

        def format_tool_results(self, tool_calls, results, response):
            return [{"role": "tool", "content": item["content"]} for item in results]

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.ui = FakeUI()
    session.provider = "openai"
    session.model = "test"
    session.server_type = "local"
    session.tools = []
    session.conversation_history = []
    session.llm_client = FailingToolClient()
    session.data_policy = DataPolicy("off")
    session.quiet = True

    session.run()

    assert session.llm_client.dispatches == 20
    assert any("Execution limit reached" in message for message in session.ui.errors)


def test_cli_rejects_giant_tool_arguments_before_json_serialization(monkeypatch):
    from types import SimpleNamespace

    import llmswap.execution as execution_module
    from llmswap.cli.mcp_cli import NaturalLanguageMCPSession
    from llmswap.security import DataPolicy

    giant = "x" * (execution_module.DEFAULT_MAX_ARGUMENT_BYTES + 1)
    original_dumps = execution_module.json.dumps

    def guarded_dumps(value, *args, **kwargs):
        if isinstance(value, dict) and value.get("payload") is giant:
            raise AssertionError("giant tool arguments reached json.dumps")
        return original_dumps(value, *args, **kwargs)

    monkeypatch.setattr(execution_module.json, "dumps", guarded_dumps)

    class FakeUI:
        def __init__(self):
            self.inputs = iter(["do work", "/quit"])

        def header(self, *args):
            pass

        def connection_status(self, *args):
            pass

        def user_prompt(self):
            return next(self.inputs)

        def assistant_response(self, message):
            pass

        def error(self, message):
            pass

        def goodbye(self):
            pass

    class Client:
        def __init__(self):
            self.round = 0
            self.dispatches = 0

        def chat(self, messages, use_mcp=False):
            self.round += 1
            if self.round == 1:
                return SimpleNamespace(
                    tool_calls=[
                        {
                            "id": "giant-1",
                            "name": "write",
                            "arguments": {"payload": giant},
                        }
                    ],
                    content="",
                )
            return SimpleNamespace(tool_calls=[], content="denied safely")

        def execute_mcp_tool(self, *args, **kwargs):
            self.dispatches += 1

        def format_tool_results(self, tool_calls, results, response):
            return [{"role": "tool", "content": results[0]["content"]}]

    session = NaturalLanguageMCPSession.__new__(NaturalLanguageMCPSession)
    session.ui = FakeUI()
    session.provider = "openai"
    session.model = "test"
    session.server_type = "local"
    session.tools = []
    session.conversation_history = []
    session.llm_client = Client()
    session.data_policy = DataPolicy("off")
    session.quiet = True

    session.run()

    assert session.llm_client.dispatches == 0
