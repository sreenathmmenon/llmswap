"""Security boundaries introduced by the v6 runtime."""

import os
import stat

import pytest

from llmswap.client import LLMClient
from llmswap.exceptions import DataPolicyViolation
from llmswap.mcp.exceptions import MCPError, MCPPermissionError
from llmswap.mcp.transports.stdio import StdioTransport
from llmswap.private_storage import atomic_write_text
from llmswap.security import (
    DataPolicy,
    DataPolicyWarning,
    find_sensitive_data,
    open_validated_url,
    validate_remote_url,
)
from llmswap.tools import Tool


def test_balanced_policy_blocks_credentials_without_echoing_them():
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    with pytest.raises(DataPolicyViolation) as caught:
        DataPolicy("balanced").protect(f"Please inspect api_key={secret}")

    assert secret not in str(caught.value)
    assert "openai_api_key" in caught.value.categories


def test_balanced_policy_warns_but_does_not_change_personal_data():
    original = "Contact customer@example.com about the request"
    with pytest.warns(DataPolicyWarning, match="email_address"):
        result = DataPolicy("balanced").protect(original)

    assert result.text == original
    assert result.action == "warn"
    assert result.summary()["categories"] == ["email_address"]


def test_redact_policy_removes_values_and_reports_categories():
    text = "Email customer@example.com; token Bearer abcdefghijklmnopqrstuvwxyz"
    result = DataPolicy("redact").protect(text)

    assert "customer@example.com" not in result.text
    assert "abcdefghijklmnopqrstuvwxyz" not in result.text
    assert result.text.count("[REDACTED]") == 2
    assert result.changed is True


def test_sensitive_findings_do_not_store_matched_values():
    findings = find_sensitive_data("user@example.com")

    assert findings[0].to_dict() == {
        "category": "email_address",
        "start": 0,
        "end": 16,
    }
    assert not hasattr(findings[0], "value")


def test_atomic_local_storage_is_private_and_replaceable(tmp_path):
    target = tmp_path / "private" / "state.json"

    atomic_write_text(target, "first")
    atomic_write_text(target, "second")

    assert target.read_text() == "second"
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/mcp",
        "http://example.com/mcp",
        "https://user:password@example.com/mcp",
        "https://169.254.169.254/mcp",
        "https://10.0.0.5/mcp",
    ],
)
def test_remote_mcp_url_rejects_unsafe_destinations(url):
    with pytest.raises(ValueError):
        validate_remote_url(url)


def test_remote_mcp_url_allows_https_and_localhost_http():
    assert validate_remote_url("https://example.com/mcp")
    assert validate_remote_url("http://localhost:8000/mcp")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/mcp?api_key=secret",
        "https://example.com/mcp#secret",
    ],
)
def test_remote_mcp_url_rejects_query_and_fragment_credentials(url):
    with pytest.raises(ValueError, match="query or fragment"):
        validate_remote_url(url)


def test_remote_mcp_connection_rejects_hostname_resolving_to_private_ip(monkeypatch):
    monkeypatch.setattr(
        "llmswap.security.socket.getaddrinfo",
        lambda *args, **kwargs: [(2, 1, 6, "", ("10.0.0.7", 443))],
    )

    with pytest.raises(ValueError, match="Private-network"):
        open_validated_url("https://apparently-public.example/mcp")


def test_stdio_mcp_environment_does_not_inherit_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-cross-boundary")
    monkeypatch.setenv("PATH", "/usr/bin")
    transport = StdioTransport(["server"])

    child_env = transport._prepare_env()

    assert child_env["PATH"] == "/usr/bin"
    assert "OPENAI_API_KEY" not in child_env


def test_stdio_mcp_explicit_environment_is_preserved(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "parent-secret")
    transport = StdioTransport(["server"], env={"SERVER_TOKEN": "explicit"})

    child_env = transport._prepare_env()

    assert child_env["SERVER_TOKEN"] == "explicit"
    assert "OPENAI_API_KEY" not in child_env


def test_mcp_tool_requires_approval_and_valid_arguments():
    client = object.__new__(LLMClient)
    calls = []
    tool = Tool(
        name="lookup",
        description="Look up a record",
        parameters={"record_id": {"type": "integer"}},
        required=["record_id"],
    )
    client._mcp_tools = {
        "lookup": {
            "definition": tool,
            "server": "test",
            "remote_name": "lookup",
        }
    }
    client._execute_mcp_tool = (
        lambda server, name, arguments, timeout=None: calls.append(arguments)
        or {"ok": True}
    )

    with pytest.raises(MCPPermissionError):
        client.execute_mcp_tool("lookup", {"record_id": 7})
    with pytest.raises(MCPError, match="failed validation"):
        client.execute_mcp_tool("lookup", {"record_id": "seven"}, approved=True)

    assert client.execute_mcp_tool("lookup", {"record_id": 7}, approved=True) == {
        "ok": True
    }
    assert calls == [{"record_id": 7}]
