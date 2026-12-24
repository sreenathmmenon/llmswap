"""WorkspaceManager integration for Arena comparison artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from llmswap.private_storage import atomic_write_text, ensure_private_dir

MAX_SAVED_COMPARISON_BYTES = 2 * 1024 * 1024
MAX_HISTORY_ITEMS = 100
MAX_RESULTS = 8
MAX_TEXT_CHARS = 512 * 1024
MAX_REPORTED_LATENCY_SECONDS = 24 * 60 * 60
MAX_REPORTED_TOKENS = 10**9


def _finite_nonnegative(value: object, *, field: str, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, bytes)):
        raise ValueError(f"{field} must be a non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be a non-negative number") from error
    if not math.isfinite(number) or not 0 <= number <= maximum:
        raise ValueError(f"{field} must be a non-negative bounded number")
    return number


def validate_comparison_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate comparison artifacts before metrics or strict JSON persistence."""

    if not isinstance(data, dict):
        raise ValueError("Comparison must be an object")
    prompt = data.get("prompt")
    results = data.get("results")
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or len(prompt) > MAX_TEXT_CHARS
    ):
        raise ValueError("Comparison prompt is invalid")
    if not isinstance(results, list) or not 0 <= len(results) <= MAX_RESULTS:
        raise ValueError("Comparison results are invalid")
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Every comparison result must be an object")
        for field in ("target", "provider", "model", "response", "error"):
            value = result.get(field)
            if value is not None and (
                not isinstance(value, str) or len(value) > MAX_TEXT_CHARS
            ):
                raise ValueError(f"Comparison {field} is invalid")
        if result.get("time") is not None:
            _finite_nonnegative(
                result["time"],
                field="Comparison latency",
                maximum=MAX_REPORTED_LATENCY_SECONDS,
            )
        if result.get("tokens") is not None:
            tokens = _finite_nonnegative(
                result["tokens"],
                field="Comparison token count",
                maximum=MAX_REPORTED_TOKENS,
            )
            if not tokens.is_integer():
                raise ValueError("Comparison token count must be an integer")
        # None means unknown pricing. A numeric cost must always be finite.
        if result.get("cost") is not None:
            _finite_nonnegative(
                result["cost"], field="Comparison cost", maximum=1_000_000_000
            )
    try:
        json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Comparison contains values that cannot be saved as JSON"
        ) from error
    return data


def _known_cost(result: Dict[str, Any]) -> float:
    value = result.get("cost")
    return (
        0.0
        if value is None
        else _finite_nonnegative(value, field="Comparison cost", maximum=1_000_000_000)
    )


def _is_manager(workspace: object) -> bool:
    return all(
        hasattr(workspace, attribute)
        for attribute in ("workspace_dir", "workspace_id", "load_workspace")
    )


def save_comparison(workspace, data: Dict[str, Any]) -> Optional[str]:
    """Persist one bounded comparison and return its private artifact path."""

    if workspace is None or not isinstance(data, dict):
        return None
    validate_comparison_data(data)

    if not _is_manager(workspace):
        # Retain compatibility with older embedding objects without pretending
        # they are WorkspaceManager instances.
        if hasattr(workspace, "log_interaction"):
            entry = format_comparison_entry(data)
            workspace.log_interaction(
                prompt=data.get("prompt", ""),
                response=entry,
                model="multi-model-comparison",
                cost=sum(
                    _known_cost(result)
                    for result in data.get("results", [])
                    if isinstance(result, dict)
                ),
            )
            path = getattr(workspace, "path", None)
            return str(Path(path) / "workspace-journal.md") if path else None
        return None

    serialized = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if len(serialized.encode("utf-8")) > MAX_SAVED_COMPARISON_BYTES:
        raise ValueError("Comparison exceeds the workspace artifact size limit")

    comparisons_dir = Path(workspace.workspace_dir) / "comparisons"
    ensure_private_dir(comparisons_dir)
    now = datetime.now(timezone.utc)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]
    artifact = comparisons_dir / f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{digest}.json"
    atomic_write_text(
        artifact, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    )

    comparison_cost = sum(
        _known_cost(result)
        for result in data.get("results", [])
        if isinstance(result, dict)
    )
    workspace.increment_statistics(comparisons_count=1, comparison_cost=comparison_cost)
    return str(artifact)


def format_comparison_entry(data: Dict[str, Any]) -> str:
    """Format a plain Markdown representation for legacy workspace adapters."""

    prompt = str(data.get("prompt", ""))
    results = (
        data.get("results", []) if isinstance(data.get("results", []), list) else []
    )
    timestamp = str(data.get("timestamp") or datetime.now(timezone.utc).isoformat())
    lines = [f"## Model Comparison - {timestamp}", "", f"**Prompt:** {prompt}", ""]
    for result in results:
        if not isinstance(result, dict):
            continue
        lines.extend(
            [
                f"### {result.get('target') or result.get('model', 'unknown')}",
                "",
                str(result.get("error") or result.get("response") or ""),
                "",
                f"- Time: {max(0.0, float(result.get('time', 0) or 0))}s",
                f"- Tokens: {max(0, int(result.get('tokens', 0) or 0))}",
                (
                    "- Estimated cost: unknown"
                    if result.get("cost") is None
                    else f"- Estimated cost: ${_known_cost(result):.4f}"
                ),
                "",
            ]
        )
    return "\n".join(lines)


def _registered_workspaces() -> List[Dict[str, Any]]:
    return []


def get_workspace(name: str):
    """Resolve an exact registered workspace ID or project name."""

    if not isinstance(name, str) or not name or len(name) > 256:
        return None
    return None


def get_or_create_workspace(name: str):
    """Return an existing workspace; Arena does not create arbitrary projects."""

    return get_workspace(name)


def list_workspaces() -> List[Dict[str, Any]]:
    """Return stable, secret-free registry records for the Arena selector."""

    return [
        {
            "workspace_id": item.get("workspace_id"),
            "project_name": item.get("project_name"),
            "last_accessed": item.get("last_accessed"),
        }
        for item in _registered_workspaces()
    ]


def get_workspace_stats(workspace) -> Dict[str, Any]:
    if _is_manager(workspace):
        statistics = workspace.load_workspace().get("statistics", {})
        return {
            "total_queries": int(statistics.get("total_queries", 0)),
            "total_cost": float(statistics.get("comparison_cost", 0) or 0),
            "comparisons": int(statistics.get("comparisons_count", 0)),
        }
    if hasattr(workspace, "get_stats"):
        return workspace.get_stats()
    return {"total_queries": 0, "total_cost": 0.0, "comparisons": 0}


def get_comparison_history(workspace) -> List[Dict[str, Any]]:
    if _is_manager(workspace):
        directory = Path(workspace.workspace_dir) / "comparisons"
        history = []
        for path in sorted(directory.glob("*.json"), reverse=True)[:MAX_HISTORY_ITEMS]:
            try:
                if path.stat().st_size > MAX_SAVED_COMPARISON_BYTES:
                    continue
                value = json.loads(path.read_text())
                if isinstance(value, dict):
                    history.append(value)
            except (OSError, json.JSONDecodeError):
                continue
        return history
    if hasattr(workspace, "get_journal"):
        return [
            entry
            for entry in workspace.get_journal()
            if isinstance(entry, dict) and entry.get("type") == "comparison"
        ][:MAX_HISTORY_ITEMS]
    return []


def export_comparison(data: Dict[str, Any], output_path: str) -> bool:
    try:
        validate_comparison_data(data)
        serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        if len(serialized.encode("utf-8")) > MAX_SAVED_COMPARISON_BYTES:
            return False
        atomic_write_text(output_path, serialized)
        return True
    except (OSError, TypeError, ValueError):
        return False
