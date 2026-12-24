"""Pluggable OS sandboxing for local MCP stdio subprocesses.

Supports:
  - macOS Seatbelt (``sandbox-exec``) with default-deny network, sensitive
    dotfile read blocking (~/.ssh, ~/.aws, ~/.gnupg, ~/.kube, ~/.llmswap, ~/.env),
    and write confinement to an ephemeral HOME directory.
  - Linux Bubblewrap (``bwrap``) with ``--unshare-net``, read-only root,
    and ephemeral HOME confinement.
  - Ephemeral empty 0700 HOME directory isolation even when OS sandbox binaries
    are unavailable (unless ``fail_closed=True`` with an explicit backend).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..exceptions import ConfigurationError

_SENSITIVE_HOME_RELPATHS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".config",
    ".llmswap",
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".docker",
)

VALID_SANDBOX_MODES = frozenset({"off", "auto", "seatbelt", "bwrap"})


@dataclass(frozen=True)
class SandboxPolicy:
    """Least-privilege OS containment policy for an MCP stdio subprocess."""

    mode: str = "auto"
    ephemeral_home: bool = True
    allow_network: bool = False
    allowed_read_paths: Tuple[str, ...] = ()
    allowed_write_paths: Tuple[str, ...] = ()
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_SANDBOX_MODES:
            raise ValueError(
                f"Unknown sandbox mode {self.mode!r}. Choose: "
                + ", ".join(sorted(VALID_SANDBOX_MODES))
            )


@dataclass
class PreparedSandbox:
    """Resolved command, isolated environment, and temp-dir cleanup handle."""

    command: List[str]
    env: Dict[str, str]
    backend: str
    ephemeral_home_dir: Optional[Path] = None
    profile_text: Optional[str] = None

    def cleanup(self) -> None:
        if self.ephemeral_home_dir is not None:
            shutil.rmtree(self.ephemeral_home_dir, ignore_errors=True)
            self.ephemeral_home_dir = None


def _seatbelt_escape(path: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError("Sandbox path must not contain control characters")
    return path.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(
    *,
    real_home: Optional[Path],
    ephemeral_home: Optional[Path],
    allow_network: bool,
    allowed_write_paths: Tuple[str, ...] = (),
) -> str:
    """Build a macOS Seatbelt profile that blocks network, dotfiles, and stray writes."""
    lines: List[str] = [
        "(version 1)",
        "(allow default)",
    ]
    if not allow_network:
        lines.append("(deny network*)")

    # Block direct reads of high-value user credentials in real $HOME.
    if real_home is not None:
        resolved_home = str(real_home.resolve())
        for rel in _SENSITIVE_HOME_RELPATHS:
            target = _seatbelt_escape(str(Path(resolved_home) / rel))
            lines.append(f'(deny file-read* (subpath "{target}"))')
            lines.append(f'(deny file-read* (literal "{target}"))')

    # Confine filesystem writes to ephemeral HOME, /dev/null, and explicit allowlist.
    lines.append("(deny file-write*)")
    lines.append('(allow file-write* (literal "/dev/null"))')
    lines.append('(allow file-write* (literal "/dev/dtracehelper"))')
    if ephemeral_home is not None:
        ephem = _seatbelt_escape(str(ephemeral_home.resolve()))
        lines.append(f'(allow file-write* (subpath "{ephem}"))')
    for write_path in allowed_write_paths:
        resolved = _seatbelt_escape(str(Path(write_path).expanduser().resolve()))
        lines.append(f'(allow file-write* (subpath "{resolved}"))')

    return "\n".join(lines) + "\n"


def build_bwrap_command(
    command: List[str],
    *,
    ephemeral_home: Optional[Path],
    allow_network: bool,
    allowed_write_paths: Tuple[str, ...] = (),
) -> List[str]:
    """Build a Linux bubblewrap command line with network and filesystem confinement."""
    bwrap = shutil.which("bwrap") or "bwrap"
    args: List[str] = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",  # nosec B108
    ]
    if not allow_network:
        args.append("--unshare-net")
    if ephemeral_home is not None:
        ephem = str(ephemeral_home.resolve())
        args.extend(["--bind", ephem, ephem, "--setenv", "HOME", ephem])
    for write_path in allowed_write_paths:
        resolved = str(Path(write_path).expanduser().resolve())
        args.extend(["--bind", resolved, resolved])
    args.append("--")
    args.extend(command)
    return args


def prepare_sandbox(
    command: List[str],
    base_env: Dict[str, str],
    policy: Optional[SandboxPolicy] = None,
) -> PreparedSandbox:
    """Wrap an MCP stdio command and environment according to ``SandboxPolicy``."""
    active = policy or SandboxPolicy(mode="off", ephemeral_home=False)
    env = dict(base_env)

    if active.mode == "off" and not active.ephemeral_home:
        return PreparedSandbox(command=list(command), env=env, backend="none")

    real_home_raw = os.environ.get("HOME")
    real_home = Path(real_home_raw).expanduser() if real_home_raw else None

    ephemeral_home_dir: Optional[Path] = None
    if active.ephemeral_home:
        ephemeral_home_dir = Path(
            tempfile.mkdtemp(prefix="llmswap-mcp-home-")
        ).resolve()
        if os.name != "nt":
            os.chmod(ephemeral_home_dir, 0o700)
        ephem_str = str(ephemeral_home_dir)
        env["HOME"] = ephem_str
        env["XDG_CONFIG_HOME"] = ephem_str
        env["XDG_CACHE_HOME"] = ephem_str
        env["TMPDIR"] = ephem_str
        env["TEMP"] = ephem_str
        env["TMP"] = ephem_str

    if active.mode == "off":
        return PreparedSandbox(
            command=list(command),
            env=env,
            backend="ephemeral_home",
            ephemeral_home_dir=ephemeral_home_dir,
        )

    # Select OS sandbox backend
    chosen: Optional[str] = None
    if active.mode == "seatbelt":
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            chosen = "seatbelt"
        elif active.fail_closed:
            if ephemeral_home_dir is not None:
                shutil.rmtree(ephemeral_home_dir, ignore_errors=True)
            raise ConfigurationError(
                "macOS sandbox-exec (Seatbelt) was explicitly requested but is unavailable"
            )
    elif active.mode == "bwrap":
        if sys.platform.startswith("linux") and shutil.which("bwrap"):
            chosen = "bwrap"
        elif active.fail_closed:
            if ephemeral_home_dir is not None:
                shutil.rmtree(ephemeral_home_dir, ignore_errors=True)
            raise ConfigurationError(
                "Linux bubblewrap (bwrap) was explicitly requested but is unavailable"
            )
    elif active.mode == "auto":
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            chosen = "seatbelt"
        elif sys.platform.startswith("linux") and shutil.which("bwrap"):
            chosen = "bwrap"

    if chosen == "seatbelt":
        sandbox_exec = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        profile = build_seatbelt_profile(
            real_home=real_home,
            ephemeral_home=ephemeral_home_dir,
            allow_network=active.allow_network,
            allowed_write_paths=active.allowed_write_paths,
        )
        wrapped = [sandbox_exec, "-p", profile, *command]
        return PreparedSandbox(
            command=wrapped,
            env=env,
            backend="seatbelt",
            ephemeral_home_dir=ephemeral_home_dir,
            profile_text=profile,
        )

    if chosen == "bwrap":
        wrapped = build_bwrap_command(
            list(command),
            ephemeral_home=ephemeral_home_dir,
            allow_network=active.allow_network,
            allowed_write_paths=active.allowed_write_paths,
        )
        return PreparedSandbox(
            command=wrapped,
            env=env,
            backend="bwrap",
            ephemeral_home_dir=ephemeral_home_dir,
        )

    return PreparedSandbox(
        command=list(command),
        env=env,
        backend="ephemeral_home" if ephemeral_home_dir is not None else "none",
        ephemeral_home_dir=ephemeral_home_dir,
    )
