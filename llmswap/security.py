"""Security utilities, unified SSRF protection, and outbound data policies for LLMSwap."""

import http.client
import ipaddress
import os
import re
import secrets
import socket
import ssl
import urllib.request
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Pattern, Tuple, Union
from urllib.parse import urlparse

from .exceptions import DataPolicyViolation

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

# Unconditionally blocked cloud metadata / link-local ranges, even when
# allow_private_network=True.
_UNCONDITIONAL_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),  # AWS/GCP/Azure IPv4 link-local IMDS
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
    ipaddress.ip_network("fd00:ec2::254/128"),  # AWS EC2 IPv6 IMDS
    ipaddress.ip_network("100.100.100.200/32"),  # Alibaba Cloud IMDS
    ipaddress.ip_network("192.0.0.192/32"),  # Oracle Cloud IMDS
)
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_USE = ipaddress.ip_network("64:ff9b:1::/48")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


@dataclass(frozen=True)
class SensitiveFinding:
    """A location and category only; the sensitive value is never retained."""

    category: str
    start: int
    end: int

    def to_dict(self) -> Dict[str, object]:
        return {"category": self.category, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class ProtectionResult:
    """Result of applying a data policy to outbound text."""

    text: str
    findings: Tuple[SensitiveFinding, ...]
    action: str

    @property
    def changed(self) -> bool:
        return self.action == "redact" and bool(self.findings)

    def summary(self) -> Dict[str, object]:
        categories = sorted({finding.category for finding in self.findings})
        return {
            "action": self.action,
            "finding_count": len(self.findings),
            "categories": categories,
            "changed": self.changed,
        }


@dataclass(frozen=True)
class StructuredProtectionResult:
    """Result of applying a data policy recursively to structured data."""

    value: Any
    findings: Tuple[SensitiveFinding, ...]
    action: str

    @property
    def changed(self) -> bool:
        return self.action == "redact" and bool(self.findings)

    def summary(self) -> Dict[str, object]:
        categories = sorted({finding.category for finding in self.findings})
        return {
            "action": self.action,
            "finding_count": len(self.findings),
            "categories": categories,
            "changed": self.changed,
        }


# Patterns are intentionally conservative. Findings store offsets and categories,
# never matched values.
_SENSITIVE_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b", re.IGNORECASE)),
    (
        "openai_api_key",
        re.compile(r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}\b", re.IGNORECASE),
    ),
    ("groq_api_key", re.compile(r"\bgsk_[A-Za-z0-9_-]{20,}\b", re.IGNORECASE)),
    ("google_api_key", re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b")),
    ("perplexity_api_key", re.compile(r"\bpplx-[A-Za-z0-9_-]{20,}\b", re.IGNORECASE)),
    ("xai_api_key", re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b", re.IGNORECASE)),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b"),
    ),
    (
        "aws_secret_key",
        re.compile(
            r"(?i)\baws[_-]?secret[_-]?(?:access[_-]?)?key\b\s*[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9/+=]{20,}"
        ),
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
        ),
    ),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    (
        "jwt_token",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
        ),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)(?:['\"])?[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
            r"refresh[_-]?token|client[_-]?secret|secret[_-]?key|subscription[_-]?key|password|passwd)"
            r"(?:['\"])?\s*[:=]\s*['\"]?[A-Za-z0-9_./+:@-]{8,}['\"]?"
        ),
    ),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}={0,2}")),
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----",
            re.IGNORECASE,
        ),
    ),
    (
        "email_address",
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    ),
    ("us_ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (
        "phone_number",
        re.compile(r"(?<!\d)(?:\+?\d[\s().-]*){10,15}(?!\d)"),
    ),
)

_CREDENTIAL_CATEGORIES = frozenset(
    {
        "openai_api_key",
        "anthropic_api_key",
        "groq_api_key",
        "google_api_key",
        "perplexity_api_key",
        "xai_api_key",
        "aws_access_key",
        "aws_secret_key",
        "github_token",
        "gitlab_token",
        "slack_token",
        "stripe_key",
        "huggingface_token",
        "jwt_token",
        "credential_assignment",
        "structured_secret_field",
        "bearer_token",
        "private_key",
    }
)

_SECRET_FIELD_KEY_RE = re.compile(
    r"(?i)(?:^|[_.-])(?:password|passwd|secret|api[_-]?key|apikey|access[_-]?token|"
    r"auth[_-]?token|refresh[_-]?token|client[_-]?secret|private[_-]?key|"
    r"authorization|cookie|credential|subscription[_-]?key|aws[_-]?secret[_-]?access[_-]?key)"
    r"(?:$|[_.-])"
)

_POLICY_RANK: Dict[str, int] = {
    "off": 0,
    "balanced": 1,
    "redact": 2,
    "strict": 3,
}


class DataPolicyWarning(UserWarning):
    """Warning that outbound text contains allowed sensitive identifiers."""


def get_min_data_policy_floor() -> Optional[str]:
    """Return the immutable minimum data-policy floor from LLMSWAP_MIN_DATA_POLICY."""
    raw = os.environ.get("LLMSWAP_MIN_DATA_POLICY")
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized not in _POLICY_RANK:
        raise ValueError(
            f"Invalid LLMSWAP_MIN_DATA_POLICY={raw!r}. Choose: "
            + ", ".join(sorted(_POLICY_RANK))
        )
    return normalized


def find_sensitive_data(text: str) -> List[SensitiveFinding]:
    """Find likely credentials and personal identifiers without retaining values."""
    if not text:
        return []
    findings: List[SensitiveFinding] = []
    occupied = set()
    text_str = str(text)
    for category, pattern in _SENSITIVE_PATTERNS:
        for match in pattern.finditer(text_str):
            span = (match.start(), match.end())
            if span in occupied:
                continue
            occupied.add(span)
            findings.append(SensitiveFinding(category, *span))
    return sorted(findings, key=lambda item: (item.start, item.end))


def _redact_findings(text: str, findings: Iterable[SensitiveFinding]) -> str:
    result = str(text)
    spans = sorted({(item.start, item.end) for item in findings})
    merged: List[List[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in reversed(merged):
        result = result[:start] + "[REDACTED]" + result[end:]
    return result


class DataPolicy:
    """Deterministic policy applied before text or structured data crosses a boundary.

    Modes:
      - ``off``: inspect nothing and send unchanged (blocked if LLMSWAP_MIN_DATA_POLICY is stricter).
      - ``balanced``: block credentials; warn on personal identifiers.
      - ``redact``: replace all detected values before sending.
      - ``strict``: block credentials and personal identifiers.
    """

    VALID_MODES = frozenset({"off", "balanced", "strict", "redact"})

    def __init__(self, mode: Optional[str] = None):
        floor = get_min_data_policy_floor()
        if mode is None:
            resolved = "balanced"
            if floor is not None and _POLICY_RANK[floor] > _POLICY_RANK[resolved]:
                resolved = floor
            self.mode = resolved
            return

        normalized = str(mode).lower().strip()
        if normalized not in self.VALID_MODES:
            raise ValueError(
                f"Unknown data policy '{mode}'. Choose: "
                + ", ".join(sorted(self.VALID_MODES))
            )
        if floor is not None and _POLICY_RANK[normalized] < _POLICY_RANK[floor]:
            raise ValueError(
                f"Data policy '{normalized}' is weaker than immutable "
                f"LLMSWAP_MIN_DATA_POLICY='{floor}'"
            )
        self.mode = normalized

    def protect(self, text: str, destination: str = "provider") -> ProtectionResult:
        if self.mode == "off":
            return ProtectionResult(str(text), (), "allow")

        findings = tuple(find_sensitive_data(text))
        if not findings:
            return ProtectionResult(str(text), (), "allow")

        categories = {finding.category for finding in findings}
        if self.mode == "redact":
            return ProtectionResult(
                _redact_findings(str(text), findings), findings, "redact"
            )

        should_block = self.mode == "strict" or bool(
            categories.intersection(_CREDENTIAL_CATEGORIES)
        )
        if should_block:
            raise DataPolicyViolation(categories, destination=destination)

        warnings.warn(
            "Outbound data policy detected allowed sensitive categories before "
            f"sending to {destination}: {', '.join(sorted(categories))}",
            DataPolicyWarning,
            stacklevel=2,
        )
        return ProtectionResult(str(text), findings, "warn")

    def protect_structured(
        self, obj: Any, destination: str = "provider"
    ) -> StructuredProtectionResult:
        """Recursively inspect and protect structured dicts/lists/strings without corrupting JSON."""
        if self.mode == "off":
            return StructuredProtectionResult(obj, (), "allow")

        all_findings: List[SensitiveFinding] = []
        actions: set[str] = set()

        def walk(node: Any) -> Any:
            if isinstance(node, Mapping):
                out: Dict[Any, Any] = {}
                for raw_key, raw_value in node.items():
                    key = raw_key
                    if isinstance(raw_key, str):
                        key_result = self.protect(raw_key, destination=destination)
                        all_findings.extend(key_result.findings)
                        actions.add(key_result.action)
                        key = key_result.text

                    if (
                        isinstance(raw_key, str)
                        and _SECRET_FIELD_KEY_RE.search(raw_key)
                        and isinstance(raw_value, str)
                        and raw_value.strip()
                        and raw_value != "[REDACTED]"
                    ):
                        finding = SensitiveFinding(
                            "structured_secret_field", 0, len(raw_value)
                        )
                        all_findings.append(finding)
                        if self.mode == "redact":
                            actions.add("redact")
                            out[key] = "[REDACTED]"
                            continue
                        raise DataPolicyViolation(
                            {"structured_secret_field"}, destination=destination
                        )

                    out[key] = walk(raw_value)
                return out

            if isinstance(node, list):
                return [walk(item) for item in node]

            if isinstance(node, tuple):
                return tuple(walk(item) for item in node)

            if isinstance(node, str):
                result = self.protect(node, destination=destination)
                all_findings.extend(result.findings)
                actions.add(result.action)
                return result.text

            return node

        protected_value = walk(obj)
        if not all_findings:
            return StructuredProtectionResult(protected_value, (), "allow")
        action = "redact" if "redact" in actions else "warn"
        return StructuredProtectionResult(protected_value, tuple(all_findings), action)


def _unwrap_embedded_addresses(address: IPAddress) -> Tuple[IPAddress, ...]:
    """Recursively unwrap IPv4-mapped, 6to4, Teredo, NAT64, and v4-compatible addresses."""
    seen: List[IPAddress] = []
    stack: List[IPAddress] = [address]

    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.append(current)
        if isinstance(current, ipaddress.IPv6Address):
            if current.ipv4_mapped is not None:
                stack.append(current.ipv4_mapped)
            if current.sixtofour is not None:
                stack.append(current.sixtofour)
            if current.teredo is not None:
                server, client = current.teredo
                stack.append(server)
                stack.append(client)
            if current in _NAT64_WELL_KNOWN or current in _NAT64_LOCAL_USE:
                embedded = ipaddress.IPv4Address(int(current) & 0xFFFFFFFF)
                stack.append(embedded)
            if current in _IPV4_COMPATIBLE and current not in {
                ipaddress.IPv6Address("::"),
                ipaddress.IPv6Address("::1"),
            }:
                embedded = ipaddress.IPv4Address(int(current) & 0xFFFFFFFF)
                stack.append(embedded)

    return tuple(seen)


def _is_unconditionally_blocked(address: IPAddress) -> bool:
    for network in _UNCONDITIONAL_BLOCKED_NETWORKS:
        if address.version == network.version and address in network:
            return True
    return False


def validate_network_address(
    value: Union[str, IPAddress],
    *,
    allow_private_network: bool,
    explicit_loopback: bool,
    error_cls: type[Exception] = ValueError,
    context: str = "network",
) -> None:
    """Unified SSRF address validator with recursive IPv6 unwrapping and IMDS blocking."""
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        base_address: IPAddress = value
    else:
        try:
            text = str(value).split("%", 1)[0]
            base_address = ipaddress.ip_address(text)
        except ValueError as error:
            raise error_cls(
                f"Endpoint resolved to an invalid {context} address"
            ) from error

    for address in _unwrap_embedded_addresses(base_address):
        if _is_unconditionally_blocked(address):
            raise error_cls(
                f"Blocked unsafe cloud metadata or link-local {context} destination"
            )
        if address.is_unspecified or address.is_multicast or address.is_link_local:
            raise error_cls(f"Unsafe {context} destination")
        if address.is_loopback:
            if not explicit_loopback:
                raise error_cls(
                    f"Host unexpectedly resolved to loopback for {context} destination"
                )
            continue
        if getattr(address, "is_reserved", False):
            raise error_cls(f"Reserved {context} destination")
        if address.is_private:
            if not allow_private_network:
                raise error_cls(
                    f"Private-network {context} endpoints require explicit opt-in"
                )
            continue
        if not address.is_global:
            raise error_cls(f"Non-public {context} destination")


def _validate_address(
    address: IPAddress,
    *,
    allow_private_network: bool,
    explicit_loopback: bool,
) -> None:
    validate_network_address(
        address,
        allow_private_network=allow_private_network,
        explicit_loopback=explicit_loopback,
        error_cls=ValueError,
        context="MCP",
    )


def validate_remote_url(
    url: str, allow_private_network: bool = False, *, resolve_host: bool = False
) -> str:
    """Validate an outbound MCP URL before any connection is attempted."""
    parsed = urlparse(str(url))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Remote MCP URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password:
        raise ValueError(
            "Credentials must be passed as headers, not embedded in an MCP URL"
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            "MCP URLs must not contain a query or fragment; pass credentials as headers"
        )

    host = parsed.hostname.lower()
    is_loopback_name = host in {"localhost", "localhost.localdomain"}
    if parsed.scheme != "https" and not is_loopback_name:
        try:
            is_loopback_name = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback_name = False
        if not is_loopback_name:
            raise ValueError(
                "Remote MCP URLs require HTTPS; HTTP is allowed only for localhost"
            )

    explicit_loopback = is_loopback_name
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address:
        explicit_loopback = address.is_loopback
        _validate_address(
            address,
            allow_private_network=allow_private_network,
            explicit_loopback=explicit_loopback,
        )
    elif resolve_host and not explicit_loopback:
        try:
            resolved = socket.getaddrinfo(
                host,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        except socket.gaierror as error:
            raise ValueError("Remote MCP hostname could not be resolved") from error
        for item in resolved:
            resolved_address = ipaddress.ip_address(str(item[4][0]).split("%", 1)[0])
            _validate_address(
                resolved_address,
                allow_private_network=allow_private_network,
                explicit_loopback=False,
            )
    return str(url)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not let an approved URL redirect into a different trust boundary."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _resolve_remote_endpoints(url: str, allow_private_network: bool):
    """Resolve and validate every address once for the ensuing connection."""

    parsed = urlparse(url)
    host = parsed.hostname
    if host is None:
        raise ValueError("Remote MCP URL must include a hostname")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    explicit_loopback = host.lower() in {"localhost", "localhost.localdomain"}
    try:
        explicit_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    try:
        records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise ValueError("Remote MCP hostname could not be resolved") from error
    endpoints = []
    seen = set()
    for family, socktype, proto, _canonname, sockaddr in records:
        if not sockaddr or not isinstance(sockaddr[0], str):
            continue
        address_text = sockaddr[0].split("%", 1)[0]
        _validate_address(
            ipaddress.ip_address(address_text),
            allow_private_network=allow_private_network,
            explicit_loopback=explicit_loopback,
        )
        key = (family, socktype, proto, sockaddr)
        if key not in seen:
            endpoints.append(key)
            seen.add(key)
    if not endpoints:
        raise ValueError("Remote MCP hostname did not resolve to a usable address")
    return endpoints


def _open_pinned_socket(endpoints, timeout, source_address=None):
    """Connect only to an address from the validated resolution snapshot."""

    last_error = None
    for family, socktype, proto, sockaddr in endpoints:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as error:
            last_error = error
            if sock is not None:
                sock.close()
    if last_error is not None:
        raise last_error
    raise OSError("No validated MCP endpoint was available")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, *, endpoints, **kwargs):
        self._pinned_endpoints = endpoints
        super().__init__(host, **kwargs)

    def connect(self):
        self.sock = _open_pinned_socket(
            self._pinned_endpoints, self.timeout, self.source_address
        )
        if self._tunnel_host:
            self._tunnel()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, *, endpoints, **kwargs):
        self._pinned_endpoints = endpoints
        super().__init__(host, **kwargs)

    def connect(self):
        self.sock = _open_pinned_socket(
            self._pinned_endpoints, self.timeout, self.source_address
        )
        server_hostname = self.host
        if self._tunnel_host:
            self._tunnel()
            server_hostname = self._tunnel_host
        self.sock = self._context.wrap_socket(
            self.sock, server_hostname=server_hostname
        )


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, endpoints):
        super().__init__()
        self._endpoints = endpoints

    def http_open(self, request):
        return self.do_open(
            lambda host, **kwargs: _PinnedHTTPConnection(
                host, endpoints=self._endpoints, **kwargs
            ),
            request,
        )


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, endpoints):
        super().__init__(context=ssl.create_default_context())
        self._endpoints = endpoints

    def https_open(self, request):
        return self.do_open(
            lambda host, **kwargs: _PinnedHTTPSConnection(
                host,
                endpoints=self._endpoints,
                context=self._context,
                **kwargs,
            ),
            request,
        )


def open_validated_url(request, *, timeout=None, allow_private_network: bool = False):
    """Open one URL with redirects disabled and DNS resolution pinned."""
    url = request.full_url if hasattr(request, "full_url") else str(request)
    validate_remote_url(url, allow_private_network=allow_private_network)
    endpoints = _resolve_remote_endpoints(url, allow_private_network)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
        _PinnedHTTPHandler(endpoints),
        _PinnedHTTPSHandler(endpoints),
    )
    return opener.open(request, timeout=timeout)  # nosec B310


def remove_sensitive_data(text: str, key_to_hide: Optional[str] = None) -> str:
    """Clean sensitive information from text."""
    if not text:
        return text

    result = _redact_findings(str(text), find_sensitive_data(str(text)))

    result = re.sub(r"sk-ant-api\d+-[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"sk-proj-[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"sk-[\w]{20,}", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"gsk_[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"AIza[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"pplx-[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"xai-[\w-]+", "[HIDDEN]", result, flags=re.IGNORECASE)
    result = re.sub(r"Bearer\s+[\w.-]+", "Bearer [HIDDEN]", result, flags=re.IGNORECASE)

    if key_to_hide and len(key_to_hide) > 8:
        result = result.replace(key_to_hide, "[HIDDEN]")

    return result


def safe_error_string(error: Exception, api_key: Optional[str] = None) -> str:
    """Convert exception to safe string for display."""
    return remove_sensitive_data(str(error), api_key)


_MUTATING_TOOL_RE = re.compile(
    r"(?i)(?:^|[_.:/-])(?:delete|remove|rm|drop|truncate|wipe|destroy|purge|"
    r"write|create|insert|update|upsert|put|post|patch|edit|modify|rename|move|"
    r"set|append|exec|execute|run|shell|bash|cmd|command|eval|spawn|kill|stop|"
    r"terminate|send|mail|email|transfer|pay|charge|deploy|publish|push|commit|"
    r"merge|chmod|chown|grant|revoke)(?:$|[_.:/-])"
)


def is_potentially_mutating_tool(tool_name: str) -> bool:
    """Return True if a tool name suggests side effects or state mutation."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        return True
    return bool(_MUTATING_TOOL_RE.search(tool_name))


def wrap_untrusted_tool_output(content: str, *, tool_name: str = "") -> str:
    """Fence untrusted tool output in randomized nonce-tagged XML delimiters."""
    nonce = secrets.token_hex(6)
    tag = f"untrusted_tool_output_{nonce}"
    safe_content = str(content).replace(f"</{tag}>", f"&lt;/{tag}&gt;")
    safe_tool = re.sub(r"[^A-Za-z0-9_.:/-]", "_", str(tool_name or "tool"))[:128]
    return (
        f'<{tag} tool="{safe_tool}" trust="untrusted">\n'
        f"{safe_content}\n"
        f"</{tag}>"
    )
