"""Deterministic tests for native async governed MCP execution."""

import asyncio
import threading
import time
from datetime import timedelta
from typing import Optional

import pytest

from llmswap.async_client import AsyncLLMClient
from llmswap.execution import (
    ExecutionEventType,
    ExecutionGuard,
    ExecutionLimits,
    MCPToolDefinition,
    RuleBasedExecutionPolicy,
)
from llmswap.mcp.exceptions import (
    MCPExecutionLimitError,
    MCPToolDeniedError,
    MCPToolExecutionError,
    MCPToolResultSchemaError,
)


def complete_tool():
    return {
        "name": "record.fetch",
        "title": "Fetch record",
        "description": "Fetch one record",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "$defs": {"identifier": {"type": "integer", "minimum": 1}},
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


def definition():
    return MCPToolDefinition.from_mcp_tool(
        server="crm", registered_name="record_fetch", raw_tool=complete_tool()
    )


class FakeAsyncMCPClient:
    def __init__(self, tools=None, result=None):
        self.tools = complete_tool() if tools is None else tools
        self.result = (
            {"structuredContent": {"found": True}} if result is None else result
        )
        self.calls = []
        self.closed = False
        self.tools_stale = False

    async def list_tools(self):
        return [self.tools]

    async def call_tool(self, name, arguments, timeout=None):
        self.calls.append((name, arguments, timeout))
        return self.result

    async def close(self):
        self.closed = True


def bare_async_client():
    client = object.__new__(AsyncLLMClient)
    client.current_provider = None
    client._retired_providers = []
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False
    client._execution_guard = ExecutionGuard()
    return client


def test_async_guard_awaits_approval_and_dispatches_the_immutable_snapshot():
    async def scenario():
        guard = ExecutionGuard()
        arguments = {"id": 7}
        invocation = guard.prepare(
            definition(), arguments, invocation_id="async-call-7"
        )
        arguments["id"] = 999
        calls = []
        events = []

        async def approve(proposed):
            await asyncio.sleep(0)
            return proposed.fingerprint == invocation.fingerprint

        async def backend(server, name, snapshot, timeout):
            calls.append((server, name, snapshot, timeout))
            return {"structuredContent": {"found": True}}

        result = await guard.execute_async(
            invocation,
            backend,
            approval_handler=approve,
            event_handler=events.append,
        )
        return result, calls, events

    result, calls, events = asyncio.run(scenario())

    assert result == {"structuredContent": {"found": True}}
    assert calls == [("crm", "record.fetch", {"id": 7}, 30.0)]
    assert [event.event for event in events] == [
        ExecutionEventType.PROPOSED,
        ExecutionEventType.VALIDATED,
        ExecutionEventType.POLICY_EVALUATED,
        ExecutionEventType.APPROVAL_REQUESTED,
        ExecutionEventType.APPROVED,
        ExecutionEventType.STARTED,
        ExecutionEventType.SUCCEEDED,
    ]


def test_async_discovery_preserves_required_additional_property_schema():
    raw_tool = complete_tool()
    raw_tool["inputSchema"] = {
        "type": "object",
        "required": ["x"],
        "additionalProperties": True,
    }

    async def scenario():
        client = bare_async_client()
        await client.add_mcp_client("crm", FakeAsyncMCPClient(tools=raw_tool))
        return client

    client = asyncio.run(scenario())

    listed = client.list_mcp_tools("crm")
    assert len(listed) == 1
    assert listed[0]["inputSchema"] == raw_tool["inputSchema"]


def test_async_guard_hard_denial_cannot_be_overridden():
    async def scenario():
        guard = ExecutionGuard()
        invocation = guard.prepare(definition(), {"id": 7})
        calls = []

        async def backend(*args):
            calls.append(args)
            return {"structuredContent": {"found": True}}

        with pytest.raises(MCPToolDeniedError):
            await guard.execute_async(
                invocation,
                backend,
                policy=RuleBasedExecutionPolicy(deny=frozenset({"crm:record.fetch"})),
                approved=True,
            )
        return calls

    assert asyncio.run(scenario()) == []


def test_async_guard_timeout_cancels_the_backend_and_emits_safe_failure():
    async def scenario():
        guard = ExecutionGuard(ExecutionLimits(timeout_seconds=0.02))
        invocation = guard.prepare(definition(), {"id": 7})
        cancelled = asyncio.Event()
        events = []

        async def backend(*unused):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        with pytest.raises(MCPToolExecutionError) as captured:
            await guard.execute_async(
                invocation,
                backend,
                approved=True,
                event_handler=events.append,
            )
        return captured.value, cancelled.is_set(), events

    error, cancelled, events = asyncio.run(scenario())

    assert cancelled is True
    assert error.details["tool_error"] is None
    assert events[-1].event is ExecutionEventType.FAILED
    assert events[-1].code == "timeout"


def test_async_guard_deadline_survives_backend_cancellation_suppression():
    async def scenario():
        import time

        guard = ExecutionGuard(ExecutionLimits(timeout_seconds=0.02))
        invocation = guard.prepare(definition(), {"id": 7})

        async def hostile_backend(*unused):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # A third-party backend must not extend LLMSwap's deadline by
                # swallowing cancellation and suspending again.
                await asyncio.Event().wait()

        started = time.monotonic()
        with pytest.raises(MCPToolExecutionError, match="timed out"):
            await guard.execute_async(invocation, hostile_backend, approved=True)
        return time.monotonic() - started

    assert asyncio.run(scenario()) < 0.15


def test_async_guard_non_yielding_backend_cannot_block_deadline_or_free_capacity():
    release = threading.Event()

    async def scenario():
        guard = ExecutionGuard(
            ExecutionLimits(timeout_seconds=0.02, max_concurrent_dispatches=1)
        )
        first = guard.prepare(definition(), {"id": 7}, invocation_id="cpu-bound-first")

        async def cpu_bound_backend(*unused):
            while not release.is_set():
                pass
            return {"structuredContent": {"found": True}}

        started = time.monotonic()
        with pytest.raises(MCPToolExecutionError, match="timed out"):
            await guard.execute_async(first, cpu_bound_backend, approved=True)
        elapsed = time.monotonic() - started

        second = guard.prepare(
            definition(), {"id": 8}, invocation_id="cpu-bound-second"
        )
        with pytest.raises(MCPExecutionLimitError) as captured:
            await guard.execute_async(second, cpu_bound_backend, approved=True)

        release.set()
        await asyncio.sleep(0.02)
        return elapsed, captured.value

    elapsed, capacity_error = asyncio.run(scenario())
    assert elapsed < 0.15
    assert capacity_error.details["reason_code"] == "dispatch_capacity_exhausted"


def test_async_dispatch_thread_start_failure_releases_capacity(monkeypatch):
    import llmswap.execution as execution_module

    original_thread = execution_module.threading.Thread

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread creation failed")

    async def scenario():
        guard = ExecutionGuard(
            ExecutionLimits(timeout_seconds=0.1, max_concurrent_dispatches=1)
        )
        first = guard.prepare(
            definition(), {"id": 7}, invocation_id="async-start-fails"
        )
        monkeypatch.setattr(execution_module.threading, "Thread", FailingThread)
        with pytest.raises(MCPToolExecutionError, match="could not be started"):
            await guard.execute_async(first, lambda *unused: None, approved=True)

        monkeypatch.setattr(execution_module.threading, "Thread", original_thread)
        second = guard.prepare(
            definition(), {"id": 8}, invocation_id="async-after-start-failure"
        )

        async def backend(*unused):
            return {"structuredContent": {"found": True}}

        return await guard.execute_async(second, backend, approved=True)

    result = asyncio.run(scenario())
    assert result["structuredContent"]["found"] is True


def test_async_guard_propagates_caller_cancellation():
    async def scenario():
        guard = ExecutionGuard()
        invocation = guard.prepare(definition(), {"id": 7})
        started = threading.Event()
        events = []

        async def backend(*unused):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            guard.execute_async(
                invocation,
                backend,
                approved=True,
                event_handler=events.append,
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return events

    events = asyncio.run(scenario())
    assert events[-1].event is ExecutionEventType.CANCELLED


def test_async_client_discovers_and_executes_a_native_mcp_client():
    async def scenario():
        client = bare_async_client()
        server = FakeAsyncMCPClient()
        await client.add_mcp_client("crm", server)
        listed = client.list_mcp_tools("crm")
        arguments = {"id": 7}
        invocation = client.prepare_mcp_tool_call(
            "record_fetch", arguments, invocation_id="sdk-call-7"
        )
        arguments["id"] = 999

        async def approve(proposed):
            return proposed.fingerprint == invocation.fingerprint

        result = await client.execute_mcp_invocation(
            invocation, approval_handler=approve, timeout=2.5
        )
        return client, server, listed, result

    client, server, listed, result = asyncio.run(scenario())

    assert client.list_mcp_servers() == ["crm"]
    assert listed[0]["remoteName"] == "record.fetch"
    assert listed[0]["inputSchema"]["$defs"]["identifier"]["minimum"] == 1
    assert listed[0]["outputSchema"]["required"] == ["found"]
    assert listed[0]["annotations"]["readOnlyHint"] is True
    assert listed[0]["_meta"] == {"example.test/category": "records"}
    assert result == {"structuredContent": {"found": True}}
    assert server.calls == [("record.fetch", {"id": 7}, 2.5)]


def test_async_mcp_discovery_has_deadline_and_tool_count_bounds():
    class HangingDiscovery(FakeAsyncMCPClient):
        async def list_tools(self):
            await asyncio.Event().wait()

    class OversizedDiscovery(FakeAsyncMCPClient):
        async def list_tools(self):
            return [complete_tool()] * (AsyncLLMClient.MAX_DISCOVERED_MCP_TOOLS + 1)

    async def scenario():
        from llmswap.mcp.exceptions import MCPConnectionError

        timeout_client = bare_async_client()
        timeout_client.MCP_DISCOVERY_TIMEOUT_SECONDS = 0.02
        hanging_server = HangingDiscovery()
        with pytest.raises(MCPConnectionError, match="Timed out discovering"):
            await timeout_client.add_mcp_client("hanging", hanging_server)

        oversized_client = bare_async_client()
        oversized_server = OversizedDiscovery()
        with pytest.raises(MCPConnectionError, match="tool discovery limit"):
            await oversized_client.add_mcp_client("oversized", oversized_server)
        return timeout_client, oversized_client, hanging_server, oversized_server

    timeout_client, oversized_client, hanging_server, oversized_server = asyncio.run(
        scenario()
    )

    assert timeout_client.list_mcp_servers() == []
    assert oversized_client.list_mcp_servers() == []
    assert hanging_server.closed is True
    assert oversized_server.closed is True


def test_concurrent_async_registrations_publish_distinct_atomic_snapshots():
    class YieldingDiscovery(FakeAsyncMCPClient):
        async def list_tools(self):
            await asyncio.sleep(0.01)
            return [self.tools]

    async def scenario():
        client = bare_async_client()
        first = YieldingDiscovery()
        second = YieldingDiscovery()
        await asyncio.gather(
            client.add_mcp_client("first", first),
            client.add_mcp_client("second", second),
        )
        return client

    client = asyncio.run(scenario())
    assert set(client.list_mcp_servers()) == {"first", "second"}
    assert len(client.list_mcp_tools()) == 2
    assert {tool["server"] for tool in client.list_mcp_tools()} == {
        "first",
        "second",
    }


def test_concurrent_duplicate_registration_closes_only_loser_exactly_once():
    class CountedCloseClient(FakeAsyncMCPClient):
        def __init__(self):
            super().__init__()
            self.close_count = 0

        async def list_tools(self):
            await asyncio.sleep(0.01)
            return [self.tools]

        async def close(self):
            self.close_count += 1
            self.closed = True

    async def scenario():
        client = bare_async_client()
        contenders = [CountedCloseClient(), CountedCloseClient()]
        results = await asyncio.gather(
            *(client.add_mcp_client("crm", contender) for contender in contenders),
            return_exceptions=True,
        )
        winner = client._mcp_servers["crm"]
        loser = next(contender for contender in contenders if contender is not winner)
        counts_before_close = (winner.close_count, loser.close_count)
        await client.close()
        return results, counts_before_close, winner.close_count, loser.close_count

    results, before_close, winner_count, loser_count = asyncio.run(scenario())
    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, ValueError) for result in results) == 1
    assert before_close == (0, 1)
    assert winner_count == 1
    assert loser_count == 1


def test_async_discovery_deadline_survives_cancellation_suppression():
    class HostileDiscovery(FakeAsyncMCPClient):
        async def list_tools(self):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.Event().wait()

    async def scenario():
        import time

        from llmswap.mcp.exceptions import MCPConnectionError

        client = bare_async_client()
        client.MCP_DISCOVERY_TIMEOUT_SECONDS = 0.02
        server = HostileDiscovery()
        started = time.monotonic()
        with pytest.raises(MCPConnectionError, match="Timed out discovering"):
            await client.add_mcp_client("hostile", server)
        return time.monotonic() - started, server.closed

    elapsed, closed = asyncio.run(scenario())
    assert elapsed < 0.15
    assert closed is True


def test_async_cancelled_discovery_closes_rejected_client_and_propagates():
    class CancelledDiscovery(FakeAsyncMCPClient):
        async def list_tools(self):
            await asyncio.Event().wait()

    async def scenario():
        client = bare_async_client()
        server = CancelledDiscovery()
        task = asyncio.create_task(client.add_mcp_client("cancelled", server))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return client, server

    client, server = asyncio.run(scenario())

    assert server.closed is True
    assert client.list_mcp_servers() == []


def test_async_discovery_has_cumulative_byte_budget_and_is_atomic():
    class OversizedCatalog(FakeAsyncMCPClient):
        async def list_tools(self):
            tools = []
            for index in range(10):
                tool = complete_tool()
                tool["name"] = f"large_{index}"
                tool["description"] = "x" * 900_000
                tools.append(tool)
            return tools

    async def scenario():
        from llmswap.mcp.exceptions import MCPConnectionError

        client = bare_async_client()
        server = OversizedCatalog()
        with pytest.raises(MCPConnectionError, match="discovery byte limit"):
            await client.add_mcp_client("oversized", server)
        return client, server

    client, server = asyncio.run(scenario())

    assert client.list_mcp_servers() == []
    assert client.list_mcp_tools() == []
    assert server.closed is True


def test_async_discovery_rejects_giant_tool_before_second_serialization(monkeypatch):
    import llmswap.execution as execution_module

    class GiantCatalog(FakeAsyncMCPClient):
        async def list_tools(self):
            tool = complete_tool()
            tool["description"] = "x" * (AsyncLLMClient.MAX_MCP_DISCOVERY_BYTES + 1)
            return [tool]

    original_dumps = execution_module.json.dumps

    def guarded_dumps(value, *args, **kwargs):
        if (
            isinstance(value, dict)
            and isinstance(value.get("description"), str)
            and len(value["description"]) > AsyncLLMClient.MAX_MCP_DISCOVERY_BYTES
        ):
            raise AssertionError("giant MCP tool reached json.dumps")
        return original_dumps(value, *args, **kwargs)

    monkeypatch.setattr(execution_module.json, "dumps", guarded_dumps)

    async def scenario():
        from llmswap.mcp.exceptions import MCPConnectionError

        client = bare_async_client()
        server = GiantCatalog()
        with pytest.raises(MCPConnectionError, match="discovery byte limit"):
            await client.add_mcp_client("giant", server)
        return client, server

    client, server = asyncio.run(scenario())

    assert client.list_mcp_servers() == []
    assert client.list_mcp_tools() == []
    assert server.closed is True


@pytest.mark.parametrize("mode", ["single", "cumulative"])
def test_async_discovery_bounds_pagination_cursor_bytes_atomically(mode):
    class CursorCatalog(FakeAsyncMCPClient):
        def __init__(self):
            super().__init__()
            self.page = 0

        async def list_tools(self, *, cursor=None):
            self.page += 1
            if mode == "single":
                next_cursor = "x" * (AsyncLLMClient.MAX_MCP_CURSOR_BYTES + 1)
            else:
                next_cursor = f"{self.page}:" + "x" * (
                    AsyncLLMClient.MAX_MCP_CURSOR_BYTES - 8
                )
            return {"tools": [], "nextCursor": next_cursor}

    async def scenario():
        from llmswap.mcp.exceptions import MCPConnectionError

        client = bare_async_client()
        expected = "cursor size limit" if mode == "single" else "cumulative cursor"
        with pytest.raises(MCPConnectionError, match=expected):
            await client.add_mcp_client("cursors", CursorCatalog())
        return client

    client = asyncio.run(scenario())

    assert client.list_mcp_servers() == []
    assert client.list_mcp_tools() == []


def test_async_collision_heavy_discovery_allocates_aliases_linearly(monkeypatch):
    class CollisionCatalog(FakeAsyncMCPClient):
        async def list_tools(self):
            return [complete_tool() for _ in range(500)]

    original = AsyncLLMClient._bounded_mcp_tool_name
    calls = 0

    def counting_bound(name):
        nonlocal calls
        calls += 1
        return original(name)

    monkeypatch.setattr(
        AsyncLLMClient, "_bounded_mcp_tool_name", staticmethod(counting_bound)
    )

    async def scenario():
        client = bare_async_client()
        await client.add_mcp_client("collisions", CollisionCatalog())
        return client

    client = asyncio.run(scenario())

    assert len(client.list_mcp_tools("collisions")) == 500
    assert calls < 2_000


def test_async_client_accepts_official_sdk_shaped_models_and_timeout():
    class SDKModel:
        def __init__(self, value):
            self.value = value

        def model_dump(self, *, mode=None, by_alias=False, exclude_none=False):
            assert mode == "json"
            assert by_alias is True
            assert exclude_none is True
            return self.value

    class ListToolsResult:
        def __init__(self, tools, next_cursor=None):
            self.tools = tools
            self.nextCursor = next_cursor

    class OfficialLikeSession:
        def __init__(self):
            self.cursors = []
            self.calls = []

        async def list_tools(self, *, cursor=None):
            self.cursors.append(cursor)
            if cursor is None:
                return ListToolsResult([SDKModel(complete_tool())], "page-2")
            second = complete_tool()
            second["name"] = "record.other"
            return ListToolsResult([SDKModel(second)])

        async def call_tool(self, name, arguments, read_timeout_seconds: float = None):
            self.calls.append((name, arguments, read_timeout_seconds))
            return SDKModel({"structuredContent": {"found": True}})

    async def scenario():
        client = bare_async_client()
        server = OfficialLikeSession()
        await client.add_mcp_client("crm", server)
        result = await client.execute_mcp_tool(
            "record_fetch", {"id": 7}, approved=True, timeout=2.5
        )
        return client, server, result

    client, server, result = asyncio.run(scenario())

    assert len(client.list_mcp_tools("crm")) == 2
    assert server.cursors == [None, "page-2"]
    assert server.calls == [("record.fetch", {"id": 7}, 2.5)]
    assert result == {"structuredContent": {"found": True}}


def test_async_client_supports_sdk2_params_pagination_and_legacy_timeout_type():
    class PaginatedRequestParams:
        def __init__(self, *, cursor):
            self.cursor = cursor

    class ListToolsResult:
        def __init__(self, tools, next_cursor=None):
            self.tools = tools
            self.next_cursor = next_cursor

    class SDK2Session:
        def __init__(self):
            self.cursors = []

        async def list_tools(self, *, params: Optional[PaginatedRequestParams] = None):
            self.cursors.append(None if params is None else params.cursor)
            if params is None:
                return ListToolsResult([complete_tool()], "second")
            second = complete_tool()
            second["name"] = "record.other"
            return ListToolsResult([second])

        async def call_tool(self, name, arguments, read_timeout_seconds=None):
            return {"structuredContent": {"found": True}}

    class LegacySession(FakeAsyncMCPClient):
        def __init__(self):
            super().__init__()
            self.timeout = None

        async def call_tool(
            self, name, arguments, read_timeout_seconds: timedelta = None
        ):
            self.timeout = read_timeout_seconds
            return {"structuredContent": {"found": True}}

    async def scenario():
        sdk2_client = bare_async_client()
        sdk2 = SDK2Session()
        await sdk2_client.add_mcp_client("sdk2", sdk2)

        legacy_client = bare_async_client()
        legacy = LegacySession()
        await legacy_client.add_mcp_client("legacy", legacy)
        await legacy_client.execute_mcp_tool(
            "record_fetch", {"id": 7}, approved=True, timeout=1.25
        )
        return sdk2_client, sdk2, legacy

    sdk2_client, sdk2, legacy = asyncio.run(scenario())

    assert len(sdk2_client.list_mcp_tools("sdk2")) == 2
    assert sdk2.cursors == [None, "second"]
    assert legacy.timeout == timedelta(seconds=1.25)


def test_async_mcp_close_has_a_local_deadline():
    class HangingClose(FakeAsyncMCPClient):
        async def close(self):
            await asyncio.Event().wait()

    async def scenario():
        client = bare_async_client()
        client.MCP_CLOSE_TIMEOUT_SECONDS = 0.02
        await client.add_mcp_client("crm", HangingClose())
        with pytest.raises(asyncio.TimeoutError):
            await client.remove_mcp_server("crm")
        return client

    client = asyncio.run(scenario())

    assert client.list_mcp_servers() == []


def test_async_mcp_blocking_sync_close_does_not_stall_event_loop():
    import time

    class BlockingClose(FakeAsyncMCPClient):
        def close(self):
            time.sleep(0.2)
            self.closed = True

    async def scenario():
        client = bare_async_client()
        client.MCP_CLOSE_TIMEOUT_SECONDS = 0.02
        server = BlockingClose()
        await client.add_mcp_client("blocking", server)
        started = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            await client.remove_mcp_server("blocking")
        return client, time.monotonic() - started

    client, elapsed = asyncio.run(scenario())

    assert elapsed < 0.15
    assert client.list_mcp_servers() == []
    assert client.list_mcp_tools() == []


def test_async_client_denies_a_target_replaced_during_approval():
    async def scenario():
        client = bare_async_client()
        original = FakeAsyncMCPClient()
        replacement = FakeAsyncMCPClient()
        await client.add_mcp_client("crm", original)
        invocation = client.prepare_mcp_tool_call("record_fetch", {"id": 7})

        async def replace_target(unused):
            client._mcp_servers["crm"] = replacement
            return True

        with pytest.raises(MCPToolDeniedError) as captured:
            await client.execute_mcp_invocation(
                invocation, approval_handler=replace_target
            )
        return captured.value, original.calls, replacement.calls

    error, original_calls, replacement_calls = asyncio.run(scenario())

    assert error.details["reason_code"] == "dispatch_target_changed"
    assert original_calls == []
    assert replacement_calls == []


def test_async_client_denies_observed_stale_tool_definitions():
    async def scenario():
        client = bare_async_client()
        server = FakeAsyncMCPClient()
        await client.add_mcp_client("crm", server)
        invocation = client.prepare_mcp_tool_call("record_fetch", {"id": 7})
        server.tools_stale = True

        with pytest.raises(MCPToolDeniedError) as prepared:
            await client.execute_mcp_invocation(invocation, approved=True)
        with pytest.raises(MCPToolDeniedError) as new_call:
            client.prepare_mcp_tool_call("record_fetch", {"id": 8})
        return prepared.value, new_call.value, server.calls

    prepared, new_call, calls = asyncio.run(scenario())

    assert prepared.details["reason_code"] == "tool_definition_changed"
    assert new_call.details["reason_code"] == "tool_definition_stale"
    assert calls == []


def test_async_client_validates_results_and_closes_every_owned_resource():
    class AsyncProvider:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    async def scenario():
        client = bare_async_client()
        server = FakeAsyncMCPClient(
            result={"structuredContent": {"found": "not-a-boolean"}}
        )
        provider = AsyncProvider()
        client.current_provider = provider
        await client.add_mcp_client("crm", server)

        with pytest.raises(MCPToolResultSchemaError) as captured:
            await client.execute_mcp_tool("record_fetch", {"id": 7}, approved=True)

        await client.close()
        return client, server, provider, captured.value

    client, server, provider, error = asyncio.run(scenario())

    assert error.details["reason_code"] == "output_schema_invalid"
    assert server.closed is True
    assert provider.closed is True
    assert client.list_mcp_servers() == []
    assert client.list_mcp_tools() == []
    assert client._mcp_enabled is False
