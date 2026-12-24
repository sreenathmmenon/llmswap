"""Small, dependency-free primitives for private and crash-safe local storage."""

import os
import re
import stat
import tempfile
from pathlib import Path
from typing import IO, Union

PathLike = Union[str, Path]

# Strip ANSI CSI, OSC, DCS/APC/PM/SOS sequences, and dangerous C0/C1 controls
# while keeping newline (\n) and tab (\t).
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC sequences (e.g., OSC 52 clipboard, title)
    r"|\x1b[PX^_][^\x1b]*\x1b\\"  # DCS / SOS / PM / APC
    r"|\x1b\[[0-?]*[ -/]*[@-~]"  # CSI sequences
    r"|\x1b[@-Z\\-_]"  # 2-byte ESC sequences
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"  # C0/C1 controls
)


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI/OSC/C0/C1 control sequences from untrusted text before TTY display."""
    if not isinstance(text, str) or not text:
        return ""
    return _ANSI_ESCAPE_RE.sub("", text)


def sanitize_csv_cell(value: object) -> str:
    """Defuse spreadsheet formula injection (=, +, -, @, tab, CR) on CSV export."""
    text = "" if value is None else str(value)
    if text and text[0] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


def _enforce_private_mode(path: Path, mode: int) -> None:
    """Apply and verify a POSIX mode; fail closed when privacy is unavailable."""
    if os.name == "nt":
        return
    os.chmod(path, mode)
    actual = stat.S_IMODE(os.stat(path, follow_symlinks=False).st_mode)
    if actual != mode:
        raise PermissionError(f"could not enforce private permissions for {path}")


def ensure_private_dir(path: PathLike) -> Path:
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink() or not directory.is_dir():
        raise OSError("private storage path must be a real directory")
    _enforce_private_mode(directory, 0o700)
    return directory


def open_private_append(
    path: PathLike, *, mode: int = 0o600, encoding: str = "utf-8"
) -> IO[str]:
    """Open a private append-only text file without symlink or umask TOCTOU races."""
    destination = Path(path).expanduser()
    ensure_private_dir(destination.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(destination), flags, mode)
    try:
        if os.name != "nt":
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("private log path must be a regular file")
            os.fchmod(fd, mode)
            actual = stat.S_IMODE(os.fstat(fd).st_mode)
            if actual != mode:
                raise PermissionError(
                    f"could not enforce private permissions for {destination}"
                )
        return os.fdopen(fd, "a", encoding=encoding)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def atomic_write_text(
    path: PathLike, text: str, *, mode: int = 0o600, encoding: str = "utf-8"
) -> Path:
    """Atomically replace a private text file in its destination directory."""
    destination = Path(path).expanduser()
    ensure_private_dir(destination.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        _enforce_private_mode(Path(temporary_name), mode)
        with os.fdopen(descriptor, "w", encoding=encoding) as temporary:
            descriptor = -1
            temporary.write(text)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination
