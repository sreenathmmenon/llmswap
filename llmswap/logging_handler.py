"""Logging handler for llmswap requests and responses."""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

from .private_storage import ensure_private_dir, open_private_append
from .security import remove_sensitive_data


class _PrivateFileHandler(logging.FileHandler):
    """FileHandler that creates and opens log files with O_NOFOLLOW and 0600 mode."""

    def _open(self):
        return open_private_append(self.baseFilename, mode=0o600, encoding="utf-8")


class LLMLogger:
    """Simple logger for LLM requests and responses."""

    def __init__(self, log_file: str, log_level: str = "info"):
        """Initialize logger with file and level.

        Args:
            log_file: Path to log file
            log_level: Logging level ("debug", "info", "warning", "error")
        """
        expanded = os.path.abspath(os.path.expanduser(log_file))
        ensure_private_dir(os.path.dirname(expanded))
        self.log_file = expanded

        # Use an unregistered per-instance logger so constructing one client
        # cannot remove or replace handlers owned by another client or by the
        # host application.
        self.logger = logging.Logger(
            f"llmswap.client.{id(self):x}",
            level=getattr(logging, log_level.upper()),
        )
        self.logger.propagate = False
        self.logger.setLevel(getattr(logging, log_level.upper()))

        # Add private file handler (O_NOFOLLOW + 0600 at creation)
        self._handler: Optional[logging.FileHandler] = _PrivateFileHandler(
            self.log_file
        )
        self._handler.setLevel(getattr(logging, log_level.upper()))

        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        self._handler.setFormatter(formatter)

        self.logger.addHandler(self._handler)

    @staticmethod
    def _safe_metadata(value: Any) -> Any:
        """Keep operational metadata serializable and secret-free."""
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return remove_sensitive_data(value)
        if isinstance(value, dict):
            safe = {}
            for key, item in value.items():
                key_text = str(key)
                if any(
                    marker in key_text.lower()
                    for marker in ("secret", "token", "key", "authorization")
                ):
                    safe[key_text] = "[HIDDEN]"
                else:
                    safe[key_text] = LLMLogger._safe_metadata(item)
            return safe
        if isinstance(value, (list, tuple)):
            return [LLMLogger._safe_metadata(item) for item in value]
        return f"<{type(value).__name__}>"

    def log_request(
        self,
        provider: str,
        model: str,
        prompt_length: int,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Log an LLM request.

        Args:
            provider: Provider name
            model: Model name
            prompt_length: Length of the prompt (for privacy, content not logged)
            metadata: Optional additional metadata
        """
        log_data = {
            "type": "request",
            "timestamp": datetime.now().isoformat(),
            "provider": provider,
            "model": model,
            "prompt_length": prompt_length,
        }

        if metadata:
            # Keep caller/provider metadata in its own namespace so it cannot
            # forge event identity, timestamps, provider/model, or measurements.
            log_data["metadata"] = self._safe_metadata(metadata)

        self.logger.info(json.dumps(log_data))

    def close(self) -> None:
        """Flush and close this instance's file handler idempotently."""

        handler = getattr(self, "_handler", None)
        if handler is None:
            return
        self.logger.removeHandler(handler)
        handler.flush()
        handler.close()
        self._handler = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def log_response(
        self,
        provider: str,
        model: str,
        response_length: int,
        latency: float,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Log an LLM response.

        Args:
            provider: Provider name
            model: Model name
            response_length: Length of the response (for privacy, content not logged)
            latency: Response latency in seconds
            metadata: Optional additional metadata (token counts, etc.)
        """
        log_data = {
            "type": "response",
            "timestamp": datetime.now().isoformat(),
            "provider": provider,
            "model": model,
            "response_length": response_length,
            "latency_seconds": round(latency, 3),
        }

        if metadata:
            log_data["metadata"] = self._safe_metadata(metadata)

        self.logger.info(json.dumps(log_data))
