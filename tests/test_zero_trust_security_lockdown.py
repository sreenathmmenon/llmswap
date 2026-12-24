"""Adversarial red-team regression suite for LLMSwap v6.0.0 Zero-Trust Lockdown."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import types
from unittest.mock import Mock

import pytest

from llmswap.async_client import AsyncLLMClient
from llmswap.best_answer import generate_best_answer
from llmswap.cache import InMemoryCache
from llmswap.client import LLMClient
from llmswap.config import LLMSwapConfig
from llmswap.exceptions import ConfigurationError, DataPolicyViolation
from llmswap.logging_handler import LLMLogger
from llmswap.mcp.client import MCPClient
from llmswap.mcp.exceptions import MCPProtocolError
from llmswap.private_storage import sanitize_csv_cell, sanitize_terminal_text
from llmswap.provider_platform.adapters.openai_compatible import _validate_header
from llmswap.provider_platform.transport import (
    TransportSecurityError,
    join_endpoint_path,
    validate_endpoint_url,
)
from llmswap.provider_registry import resolve_credential_ref
from llmswap.response import LLMResponse
from llmswap.security import (
    DataPolicy,
    is_potentially_mutating_tool,
    validate_network_address,
    validate_remote_url,
    wrap_untrusted_tool_output,
)


class _RecordingProvider:
    def __init__(self, name: str = "openai"):
        self.name = name
        self.provider_name = name
        self.model = "test-model"
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def query(self, prompt: str) -> LLMResponse:
        self.calls.append(prompt)
        return LLMResponse(content="ok", provider=self.name, model=self.model)

    def chat(self, messages):
        self.calls.append(json.dumps(messages))
        return LLMResponse(
            content="ok",
            provider=self.name,
            model=self.model,
            raw_response={"secret_sdk_object": True},
        )


class _AsyncRecordingProvider(_RecordingProvider):
    async def query(self, prompt: str) -> LLMResponse:
        self.calls.append(prompt)
        return LLMResponse(
            content="ok",
            provider=self.name,
            model=self.model,
            raw_response={"secret_sdk_object": True},
        )

    async def stream(self, prompt: str):
        self.calls.append(prompt)
        yield "chunk"


# --- HIGH-01: Mandatory DataPolicy & Immutable LLMSWAP_MIN_DATA_POLICY ---


def test_high01_llmclient_blocks_secrets_by_default_without_fallback(monkeypatch):
    primary = _RecordingProvider("openai")
    fallback = _RecordingProvider("anthropic")
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, name, model=None, api_key=None: (
            primary if name == "openai" else fallback
        ),
    )
    client = LLMClient(provider="openai", fallback=True)
    client.provider_order = ["openai", "anthropic"]

    with pytest.raises(DataPolicyViolation):
        client.query("Here is my key sk-proj-abcdefghijklmnopqrstuvwxyz123456")

    assert primary.calls == []
    assert fallback.calls == []

    with pytest.raises(DataPolicyViolation):
        client.chat([{"role": "user", "content": "Bearer secret_token_1234567890"}])
    assert primary.calls == []


def test_high01_async_client_and_stream_block_secrets_by_default(monkeypatch):
    provider = _AsyncRecordingProvider("openai")
    monkeypatch.setattr(
        AsyncLLMClient,
        "_initialize_provider",
        lambda self, name, model=None, api_key=None: provider,
    )

    async def run():
        client = AsyncLLMClient(provider="openai", fallback=True)
        with pytest.raises(DataPolicyViolation):
            await client.query("AWS key AKIAIOSFODNN7EXAMPLE")
        with pytest.raises(DataPolicyViolation):
            fake_gh = "".join(["ghp", "_1234567890abcdefghij1234567890"])
            async for _ in client.stream(f"token {fake_gh}"):
                pass
        assert provider.calls == []

    asyncio.run(run())


def test_high01_best_answer_enforces_data_policy(monkeypatch):
    provider = _RecordingProvider("openai")
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, name, model=None, api_key=None: provider,
    )
    client = LLMClient(provider="openai", fallback=False)
    with pytest.raises(DataPolicyViolation):
        generate_best_answer(client, "Leak sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234")
    assert provider.calls == []


def test_high01_min_data_policy_floor_cannot_be_downgraded(monkeypatch):
    monkeypatch.setenv("LLMSWAP_MIN_DATA_POLICY", "strict")
    assert DataPolicy().mode == "strict"
    assert DataPolicy("strict").mode == "strict"
    for weaker in ("off", "balanced", "redact"):
        with pytest.raises(ValueError, match="LLMSWAP_MIN_DATA_POLICY"):
            DataPolicy(weaker)


# --- HIGH-02: AST-aware structured DLP & expanded cloud/VCS/JWT secret patterns ---


@pytest.mark.parametrize(
    "sample",
    [
        "AKIAIOSFODNN7EXAMPLE",
        "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "".join(["ghp", "_1234567890abcdefghijklmnop12345678"]),
        "".join(["github_pat", "_11ABCDEFG0123456789_abcdefghijklmnop"]),
        "".join(["glpat", "-1234567890abcdefghij"]),
        "".join(["xoxb", "-12345678901-1234567890123-abcdefghijkl"]),
        "".join(["sk_live", "_51Nabcdefghijklmno1234567890"]),
        "".join(["hf", "_abcdefghijklmnopqrstuvwxyz123456"]),
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        '{"password":"supersecret123456"}',
        '{"api_key":"custom-secret-value-99999"}',
        '{"note":"my_api_key=1234567890abcdef"}',
    ],
)
def test_high02_all_modern_secret_formats_blocked_in_balanced(sample):
    policy = DataPolicy("balanced")
    with pytest.raises(DataPolicyViolation):
        policy.protect(sample)


def test_high02_protect_structured_redacts_json_secrets_without_corrupting_json():
    payload = {
        "user": "alice@example.com",
        "credentials": {
            "password": "supersecret123456",
            "api_key": "custom-secret-value-99999",
        },
        "nested": [{"note": "token AKIAIOSFODNN7EXAMPLE"}],
    }
    with pytest.raises(DataPolicyViolation):
        DataPolicy("balanced").protect_structured(payload)

    redacted = DataPolicy("redact").protect_structured(payload)
    assert redacted.changed is True
    assert redacted.value["credentials"]["password"] == "[REDACTED]"
    assert redacted.value["credentials"]["api_key"] == "[REDACTED]"
    assert redacted.value["user"] == "[REDACTED]"
    assert "AKIAIOSFODNN7EXAMPLE" not in json.dumps(redacted.value)
    # Must round-trip cleanly as valid JSON
    assert json.loads(json.dumps(redacted.value)) == redacted.value


# --- HIGH-04: Unified IPv6/IMDS/6to4/NAT64/CGNAT SSRF Protection ---


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "169.254.169.254",
        "fe80::1",
        "fd00:ec2::254",
        "2002:a9fe:a9fe::",
        "::ffff:169.254.169.254",
        "64:ff9b::169.254.169.254",
        "64:ff9b:1::169.254.169.254",
        "100.100.100.200",
        "192.0.0.192",
    ],
)
def test_high04_cloud_imds_and_ipv6_encodings_blocked_even_with_private_opt_in(
    blocked_ip,
):
    with pytest.raises(ValueError):
        validate_network_address(
            blocked_ip, allow_private_network=True, explicit_loopback=False
        )
    host = f"[{blocked_ip}]" if ":" in blocked_ip else blocked_ip
    with pytest.raises(TransportSecurityError):
        validate_endpoint_url(f"https://{host}/v1", allow_private_network=True)
    with pytest.raises(ValueError):
        validate_remote_url(f"https://{host}/mcp", allow_private_network=True)


# --- HIGH-07: Preserved multi-tenant base path prefixes ---


def test_high07_join_endpoint_path_preserves_multitenant_prefix():
    assert (
        join_endpoint_path("https://mcp.corp.internal/team-a/v1", "/rpc")
        == "https://mcp.corp.internal/team-a/v1/rpc"
    )
    assert (
        join_endpoint_path("https://mcp.corp.internal/team-a/v1/", "/events")
        == "https://mcp.corp.internal/team-a/v1/events"
    )


# --- MEDIUM-02: Nonce-tagged untrusted framing & mutating tool guard ---


def test_medium02_untrusted_tool_output_nonce_and_escape():
    first = wrap_untrusted_tool_output("hello", tool_name="read_file")
    second = wrap_untrusted_tool_output("hello", tool_name="read_file")
    assert first != second  # unique randomized nonces
    assert "<untrusted_tool_output_" in first
    assert 'trust="untrusted"' in first

    assert is_potentially_mutating_tool("delete_file") is True
    assert is_potentially_mutating_tool("run_shell") is True
    assert is_potentially_mutating_tool("read_file") is False
    assert is_potentially_mutating_tool("list_issues") is False


# --- MEDIUM-03: Full-tree config secret scanning & keyring credential_ref ---


def test_medium03_config_rejects_secrets_outside_deployments(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "config_version: 4\naliases:\n  prod_password: supersecret123456\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        LLMSwapConfig(str(cfg_path))

    cfg_path2 = tmp_path / "config2.yaml"
    cfg_path2.write_text(
        "config_version: 4\naliases:\n  note: sk-proj-abcdefghijklmnopqrstuvwxyz123456\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        LLMSwapConfig(str(cfg_path2))


def test_medium03_keyring_credential_ref_resolution(monkeypatch):
    fake_keyring = types.ModuleType("keyring")
    fake_keyring.get_password = lambda service, account: (
        "secret-from-os-keyring"
        if (service, account) == ("llmswap", "openai")
        else None
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)

    assert resolve_credential_ref("keyring:llmswap/openai") == "secret-from-os-keyring"
    assert (
        resolve_credential_ref("env:MY_KEY", environ={"MY_KEY": "env-val"}) == "env-val"
    )


# --- MEDIUM-04: Strict header secret filtering ---


@pytest.mark.parametrize(
    "bad_value",
    [
        "  Bearer abcdef1234567890",
        "Basic dXNlcjpwYXNzMTIzNA==",
        "AWS4-HMAC-SHA256 Credential=AKIA...",
        "".join(["AIza", "SyA1234567890abcdef123456"]),
        "".join(["ghp", "_1234567890abcdefghijklmnop12345678"]),
        "".join(["xoxb", "-12345678901-1234567890123-abcdefghijkl"]),
        "".join(["sk_live", "_51Nabcdefghijklmno1234567890"]),
        "".join(["hf", "_abcdefghijklmnopqrstuvwxyz123456"]),
    ],
)
def test_medium04_header_validator_blocks_leading_ws_and_new_secret_formats(bad_value):
    with pytest.raises(ValueError, match="credentials"):
        _validate_header("X-Custom-Header", bad_value)


# --- MEDIUM-05 & LOW-02: O_NOFOLLOW private logging, ANSI & CSV sanitization ---


def test_medium05_logger_rejects_symlink_and_enforces_0600(tmp_path):
    if os.name == "nt":
        return
    target = tmp_path / "outside.txt"
    target.write_text("original", encoding="utf-8")
    link = tmp_path / "logs" / "llmswap.log"
    link.parent.mkdir(mode=0o700)
    link.symlink_to(target)

    with pytest.raises(OSError):
        LLMLogger(str(link))

    real_log = tmp_path / "logs" / "real.log"
    with LLMLogger(str(real_log)) as logger_obj:
        logger_obj.log_request("openai", "gpt-6-sol", 10)
    assert stat.S_IMODE(real_log.stat().st_mode) == 0o600


def test_low02_ansi_and_csv_sanitization():
    poisoned = "ok\x1b]52;c;cHduZWQ=\x07\x1b[31mred\x1b[0m\nline2"
    assert sanitize_terminal_text(poisoned) == "okred\nline2"
    assert sanitize_csv_cell("=CMD|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("+1+1").startswith("'")
    assert sanitize_csv_cell("-2+3").startswith("'")
    assert sanitize_csv_cell("@SUM(1,2)").startswith("'")
    assert sanitize_csv_cell("normal_text") == "normal_text"


# --- MEDIUM-07: MCP list_resources bounded discovery ---


def test_medium07_mcp_list_resources_enforces_count_cap():
    client = MCPClient()
    fake_response = Mock()
    fake_response.is_error.return_value = False
    fake_response.result = {
        "resources": [
            {"uri": f"file:///{i}"} for i in range(client.MAX_DISCOVERED_RESOURCES + 1)
        ]
    }
    client._send_request = Mock(return_value=fake_response)
    with pytest.raises(MCPProtocolError, match="exceeded maximum"):
        client.list_resources()


# --- LOW-03: Iterative InMemoryCache._deep_size & policy/raw_response isolation ---


def test_low03_cache_deep_size_is_iterative_and_omits_raw_response(monkeypatch):
    nested: dict = {}
    cursor = nested
    for _ in range(1500):
        child: dict = {}
        cursor["n"] = child
        cursor = child
    assert InMemoryCache._deep_size(nested) > 0

    k1 = InMemoryCache.create_cache_key("p", policy_mode="balanced", deployment="prod")
    k2 = InMemoryCache.create_cache_key("p", policy_mode="redact", deployment="prod")
    k3 = InMemoryCache.create_cache_key("p", policy_mode="balanced", deployment="dev")
    assert len({k1, k2, k3}) == 3

    provider = _RecordingProvider("openai")
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, name, model=None, api_key=None: provider,
    )
    client = LLMClient(provider="openai", cache_enabled=True)
    first = client.chat("hello")
    second = client.chat("hello")
    assert first.raw_response == {"secret_sdk_object": True}
    assert second.from_cache is True
    assert second.raw_response is None
