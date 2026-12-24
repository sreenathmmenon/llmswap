"""End-to-end SDK integration tests for governed MCP execution."""

from types import SimpleNamespace

import pytest

from llmswap.client import LLMClient
from llmswap.execution import MCPToolDefinition, RuleBasedExecutionPolicy
from llmswap.mcp.exceptions import MCPError, MCPToolDeniedError
from llmswap.tools import Tool


class FakeMCPClient:
    def __init__(self, tools):
        self.tools = tools
        self.closed = False
        self.tools_stale = False
        self.calls = []
        self.result = {"structuredContent": {"found": True}}

    def list_tools(self):
        return self.tools

    def close(self):
        self.closed = True

    def call_tool(self, name, arguments, timeout=None):
        self.calls.append((name, arguments, timeout))
        return self.result


def bare_client(tools):
    client = object.__new__(LLMClient)
    client._mcp_servers = {"crm": FakeMCPClient(tools)}
    client._mcp_tools = {}
    client._mcp_enabled = True
    return client


def complete_tool(description="Fetch a record", name="record.fetch"):
    return {
        "name": name,
        "title": "Fetch record",
        "description": description,
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "$defs": {
                "identifier": {"type": "integer", "minimum": 1},
            },
            "properties": {"id": {"$ref": "#/$defs/identifier"}},
            "required": ["id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"found": {"type": "boolean"}},
            "required": ["found"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
        "_meta": {"example.test/category": "records"},
    }


def test_discovery_preserves_complete_schema_and_skips_malformed_tools(caplog):
    malformed_ref = {
        "name": "unsafe",
        "inputSchema": {"$ref": "https://attacker.invalid/schema.json"},
    }
    client = bare_client([complete_tool(), {"description": "no name"}, malformed_ref])

    client._discover_mcp_tools("crm")

    assert list(client._mcp_tools) == ["record_fetch"]
    listed = client.list_mcp_tools("crm")
    assert listed[0]["remoteName"] == "record.fetch"
    assert listed[0]["inputSchema"]["additionalProperties"] is False
    assert listed[0]["inputSchema"]["$defs"]["identifier"]["minimum"] == 1
    assert listed[0]["outputSchema"]["required"] == ["found"]
    assert listed[0]["annotations"]["readOnlyHint"] is True
    assert listed[0]["_meta"] == {"example.test/category": "records"}
    assert len(listed[0]["definitionDigest"]) == 64

    provider_tool = client._mcp_tools["record_fetch"]["definition"]
    assert (
        provider_tool.to_openai_format()["function"]["parameters"]
        == complete_tool()["inputSchema"]
    )
    assert (
        provider_tool.to_anthropic_format()["input_schema"]
        == complete_tool()["inputSchema"]
    )
    assert (
        provider_tool.to_gemini_format()["parameters"] == complete_tool()["inputSchema"]
    )
    assert "Skipped malformed MCP tool" in caplog.text

    listed[0]["inputSchema"]["properties"].clear()
    assert "id" in client.list_mcp_tools("crm")[0]["inputSchema"]["properties"]


def test_explicit_mcp_chat_fails_closed_when_provider_lacks_tool_capability():
    class PlainProvider:
        def __init__(self):
            self.chat_calls = 0

        def chat(self, messages):
            self.chat_calls += 1
            return SimpleNamespace(content="plain")

    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    provider = PlainProvider()
    client.current_provider = provider

    with pytest.raises(MCPError, match="does not support MCP"):
        client.chat("use the tool", use_mcp=True)

    assert provider.chat_calls == 0


def test_discovery_preserves_required_names_allowed_by_additional_properties():
    raw_tool = complete_tool()
    raw_tool["inputSchema"] = {
        "type": "object",
        "required": ["x"],
        "additionalProperties": True,
    }
    client = bare_client([raw_tool])

    client._discover_mcp_tools("crm")

    provider_tool = client._mcp_tools["record_fetch"]["definition"]
    assert provider_tool.parameters == {}
    assert provider_tool.required == ["x"]
    assert (
        provider_tool.to_openai_format()["function"]["parameters"]
        == raw_tool["inputSchema"]
    )
    assert (
        provider_tool.to_anthropic_format()["input_schema"] == raw_tool["inputSchema"]
    )
    assert provider_tool.to_gemini_format()["parameters"] == raw_tool["inputSchema"]


def test_discovery_bounds_long_provider_alias_without_changing_remote_name():
    remote_name = "fetch_" + ("record_" * 20)
    client = bare_client([complete_tool(name=remote_name)])

    client._discover_mcp_tools("crm")

    registered_name = next(iter(client._mcp_tools))
    assert len(registered_name) == 64
    assert registered_name.replace("_", "").isalnum()
    assert client.list_mcp_tools()[0]["remoteName"] == remote_name


def test_collision_heavy_discovery_allocates_aliases_in_linear_work(monkeypatch):
    tool_count = 400
    client = bare_client([complete_tool(name="same.name") for _ in range(tool_count)])
    original = LLMClient._bounded_mcp_tool_name
    calls = 0

    def counted(name):
        nonlocal calls
        calls += 1
        return original(name)

    monkeypatch.setattr(LLMClient, "_bounded_mcp_tool_name", staticmethod(counted))

    client._discover_mcp_tools("crm")

    assert len(client._mcp_tools) == tool_count
    assert len(set(client._mcp_tools)) == tool_count
    assert calls < tool_count * 4


def test_public_discovery_limit_failure_leaves_no_registration(monkeypatch):
    import llmswap.mcp
    from llmswap.mcp.exceptions import MCPError

    created = []

    class ExcessiveMCPClient:
        def __init__(self, **kwargs):
            self.closed = False
            created.append(self)

        def connect_stdio(self, command):
            pass

        def list_tools(self):
            return [
                complete_tool(name=f"tool_{index}")
                for index in range(LLMClient.MAX_MCP_DISCOVERED_TOOLS + 1)
            ]

        def close(self):
            self.closed = True

    monkeypatch.setattr(llmswap.mcp, "MCPClient", ExcessiveMCPClient)
    client = object.__new__(LLMClient)
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False

    with pytest.raises(MCPError, match="tool limit"):
        client.add_mcp_server("excessive", command=["fake-server"])

    assert created[0].closed is True
    assert client._mcp_servers == {}
    assert client._mcp_tools == {}
    assert client._mcp_enabled is False


def test_prepared_invocation_dispatches_exact_remote_call_with_timeout():
    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    server = client._mcp_servers["crm"]
    arguments = {"id": 7}
    invocation = client.prepare_mcp_tool_call(
        "record_fetch", arguments, invocation_id="provider-call-7"
    )
    arguments["id"] = 999

    result = client.execute_mcp_invocation(
        invocation,
        approval_handler=lambda proposed: proposed.fingerprint
        == invocation.fingerprint,
        timeout=2.5,
    )

    assert result == {"structuredContent": {"found": True}}
    assert server.calls == [("record.fetch", {"id": 7}, 2.5)]


def test_stale_tool_definition_and_hard_deny_never_dispatch():
    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    invocation = client.prepare_mcp_tool_call("record_fetch", {"id": 7})
    calls = []
    client._execute_mcp_tool = lambda *args, **kwargs: calls.append(args)

    replacement = MCPToolDefinition.from_mcp_tool(
        server="crm",
        registered_name="record_fetch",
        raw_tool=complete_tool(description="Changed after approval"),
    )
    client._mcp_tools["record_fetch"]["execution_definition"] = replacement
    with pytest.raises(MCPToolDeniedError) as stale:
        client.execute_mcp_invocation(invocation, approved=True)
    assert stale.value.details["reason_code"] == "tool_definition_changed"

    client._mcp_tools["record_fetch"]["execution_definition"] = invocation.tool
    with pytest.raises(MCPToolDeniedError):
        client.execute_mcp_invocation(
            invocation,
            approved=True,
            policy=RuleBasedExecutionPolicy(deny=frozenset({"crm:record.fetch"})),
        )
    assert calls == []


def test_approval_time_target_replacement_is_denied_before_dispatch():
    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    invocation = client.prepare_mcp_tool_call("record_fetch", {"id": 7})
    original_server = client._mcp_servers["crm"]
    calls = []
    events = []
    client._execute_mcp_tool = lambda *args, **kwargs: calls.append(args)

    def replace_connection(proposed):
        client._mcp_servers["crm"] = FakeMCPClient([complete_tool()])
        return True

    with pytest.raises(MCPToolDeniedError) as captured:
        client.execute_mcp_invocation(
            invocation,
            approval_handler=replace_connection,
            event_handler=events.append,
        )

    assert captured.value.details["reason_code"] == "dispatch_target_changed"
    assert calls == []
    assert events[-1].event.value == "denied"
    assert original_server.closed is False


def test_observed_tool_list_change_denies_prepared_and_new_calls():
    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    invocation = client.prepare_mcp_tool_call("record_fetch", {"id": 7})
    server = client._mcp_servers["crm"]
    server.tools_stale = True

    with pytest.raises(MCPToolDeniedError) as prepared:
        client.execute_mcp_invocation(invocation, approved=True)
    with pytest.raises(MCPToolDeniedError) as new_call:
        client.prepare_mcp_tool_call("record_fetch", {"id": 8})

    assert prepared.value.details["reason_code"] == "tool_definition_changed"
    assert new_call.value.details["reason_code"] == "tool_definition_stale"
    assert server.calls == []


def test_chat_does_not_mutate_caller_tool_list_when_adding_mcp_tools():
    class FakeProvider:
        def chat(self, messages):
            return SimpleNamespace(metadata={}, usage=None, content="ok")

        def chat_with_tools(self, messages, tools):
            self.received = tools
            return SimpleNamespace(metadata={}, usage=None, content="ok")

    client = bare_client([complete_tool()])
    client._discover_mcp_tools("crm")
    client.current_provider = FakeProvider()
    client._chat_session_active = False
    supplied_tool = Tool(
        "local_lookup", "Look up local data", {"key": {"type": "string"}}
    )
    supplied = [supplied_tool]

    client.chat("hello", tools=supplied, use_mcp=True)

    assert supplied == [supplied_tool]
    assert client.current_provider.received[0] is supplied_tool
    assert client.current_provider.received[1].name == "record_fetch"


def test_client_close_releases_every_mcp_server_and_provider():
    class CloseableProvider:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    first = FakeMCPClient([])
    second = FakeMCPClient([])
    client = object.__new__(LLMClient)
    client._mcp_servers = {"first": first, "second": second}
    client._mcp_tools = {
        "one": {"server": "first"},
        "two": {"server": "second"},
    }
    client._mcp_enabled = True
    client.current_provider = CloseableProvider()

    client.close()

    assert first.closed is True
    assert second.closed is True
    assert client.current_provider.closed is True
    assert client._mcp_servers == {}
    assert client._mcp_tools == {}
    assert client._mcp_enabled is False


def test_connection_failure_closes_client_before_registry_insertion(monkeypatch):
    import llmswap.mcp
    from llmswap.mcp.exceptions import MCPConnectionError

    created = []

    class FailingMCPClient:
        def __init__(self, **kwargs):
            self.closed = False
            created.append(self)

        def connect_stdio(self, command):
            raise MCPConnectionError("initialize failed")

        def close(self):
            self.closed = True

    monkeypatch.setattr(llmswap.mcp, "MCPClient", FailingMCPClient)
    client = object.__new__(LLMClient)
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False

    with pytest.raises(MCPConnectionError):
        client.add_mcp_server("broken", command=["fake-server"])

    assert len(created) == 1
    assert created[0].closed is True
    assert client._mcp_servers == {}
