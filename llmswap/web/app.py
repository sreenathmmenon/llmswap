"""Secure, bounded Flask application for the local LLMSwap Arena."""

from __future__ import annotations

import ipaddress
import json
import math
import secrets
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, Response, g, jsonify, render_template_string, request

from ..provider_registry import PROVIDER_SPECS, get_provider_credential_env_keys
from ..security import safe_error_string
from .comparison import (
    DEFAULT_ARENA_TIMEOUT_SECONDS,
    MAX_ARENA_MODELS,
    MAX_ARENA_PROMPT_CHARS,
    MAX_MODEL_TARGET_CHARS,
    ArenaCapacityError,
    compare_models,
    compare_models_streaming,
    detect_winner,
)
from .workspace_integration import get_workspace, list_workspaces, save_comparison

MAX_REQUEST_BYTES = 1024 * 1024
MAX_CANDIDATE_CHARS = 256 * 1024
MAX_CANDIDATE_TOTAL_CHARS = 512 * 1024
MAX_REPORTED_LATENCY_SECONDS = 24 * 60 * 60
MAX_REPORTED_TOKENS = 10**9
ARENA_TOKEN_COOKIE = "llmswap_arena_token"


class _OwnedJudgeDescriptor:
    """Own the real judge client inside the deadline worker that uses it."""

    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model

    def get_current_provider(self) -> str:
        return self.provider

    def get_current_model(self) -> str:
        return self.model

    def query(self, prompt: str, **kwargs):
        from llmswap import LLMClient

        client = LLMClient(
            provider=self.provider,
            model=self.model,
            fallback=False,
            cache_enabled=False,
            workspace_enabled=False,
        )
        try:
            return client.query(prompt, **kwargs)
        finally:
            client.close()


def _loopback_host(host_header: str) -> bool:
    """Strictly validate RFC 9110 Host header as loopback only (rejects userinfo '@')."""
    from urllib.parse import urlsplit

    if not isinstance(host_header, str) or not host_header:
        return False
    if any(
        ch in host_header for ch in ("@", "/", "\\", " ", "\t", "\r", "\n", "?", "#")
    ):
        return False
    try:
        parsed = urlsplit(f"//{host_header}")
        if parsed.username is not None or parsed.password is not None:
            return False
        hostname = parsed.hostname
        if hostname is None:
            return False
        _ = parsed.port
        return (
            hostname.lower() == "localhost"
            or ipaddress.ip_address(hostname).is_loopback
        )
    except (TypeError, ValueError):
        return False


def _json_object() -> Dict[str, Any] | None:
    if not request.is_json:
        return None
    value = request.get_json(silent=True)
    return value if isinstance(value, dict) else None


def _prompt(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Prompt is required")
    text = value.strip()
    if len(text) > MAX_ARENA_PROMPT_CHARS:
        raise ValueError(
            f"Prompt exceeds the {MAX_ARENA_PROMPT_CHARS}-character Arena limit"
        )
    return text


def _model_targets(value: object) -> List[str]:
    if not isinstance(value, list) or not value:
        raise ValueError("At least one model is required")
    if len(value) > MAX_ARENA_MODELS:
        raise ValueError(f"Select at most {MAX_ARENA_MODELS} models")
    if any(
        not isinstance(item, str)
        or not item.strip()
        or len(item) > MAX_MODEL_TARGET_CHARS
        for item in value
    ):
        raise ValueError("Every model target must be a non-empty bounded string")
    targets = [item.strip() for item in value]
    if len(set(targets)) != len(targets):
        raise ValueError("Model targets must be unique")
    return targets


def _bounded_nonnegative_number(value: object, *, maximum: float, field: str) -> float:
    candidate: int | float | str | bytes
    if value is None or value == "":
        candidate = 0
    elif isinstance(value, bool) or not isinstance(value, (int, float, str, bytes)):
        raise ValueError(f"{field} must be a non-negative number")
    else:
        candidate = value
    try:
        number = float(candidate)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be a non-negative number") from error
    if not math.isfinite(number) or number < 0 or number > maximum:
        raise ValueError(f"{field} must be a non-negative bounded number")
    return number


def _bounded_nonnegative_integer(value: object, *, maximum: int, field: str) -> int:
    number = _bounded_nonnegative_number(value, maximum=maximum, field=field)
    if not number.is_integer():
        raise ValueError(f"{field} must be an integer")
    return int(number)


def create_app(
    testing: bool = False,
    access_token: str | None = None,
    bootstrap_code: str | None = None,
):
    import time as _time

    app = Flask(__name__)
    active_token = (
        access_token
        if access_token is not None
        else (None if testing else secrets.token_urlsafe(32))
    )
    active_bootstrap = (
        bootstrap_code
        if bootstrap_code is not None
        else (secrets.token_urlsafe(24) if active_token is not None else None)
    )
    bootstrap_store: Dict[str, float] = (
        {active_bootstrap: _time.monotonic() + 60.0} if active_bootstrap else {}
    )
    app.config.update(
        TESTING=testing,
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
        ARENA_ACCESS_TOKEN=active_token,
        ARENA_BOOTSTRAP_CODE=active_bootstrap,
        ARENA_BOOTSTRAP_STORE=bootstrap_store,
        ARENA_REQUEST_TIMEOUT_SECONDS=DEFAULT_ARENA_TIMEOUT_SECONDS,
    )

    from llmswap.best_answer import load_customer_env

    load_customer_env()
    template_path = Path(__file__).parent / "templates" / "index.html"
    index_html = (
        template_path.read_text() if template_path.is_file() else get_inline_template()
    )

    @app.before_request
    def _request_nonce():
        g.csp_nonce = secrets.token_urlsafe(18)
        if not _loopback_host(request.host):
            return jsonify({"error": "Arena accepts only loopback Host headers"}), 403

        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != f"{request.scheme}://{request.host}":
            return jsonify({"error": "Cross-origin Arena request rejected"}), 403
        if request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
            return jsonify({"error": "Cross-site Arena request rejected"}), 403

        token = app.config.get("ARENA_ACCESS_TOKEN")
        if token is None or request.path in {"/health", "/", "/api/auth/exchange"}:
            return None
        # Port-isolated header auth only (zero RFC 6265 cookies on loopback).
        supplied = request.headers.get("X-LLMSwap-Arena-Token")
        if not supplied or not secrets.compare_digest(supplied, token):
            return jsonify({"error": "Arena access token is required"}), 401
        return None

    @app.post("/api/auth/exchange")
    def exchange_bootstrap():
        token = app.config.get("ARENA_ACCESS_TOKEN")
        if token is None:
            return jsonify({"token": None}), 200
        data = _json_object()
        if data is None:
            return jsonify({"error": "JSON object required"}), 400
        supplied_code = data.get("bootstrap")
        if not isinstance(supplied_code, str) or not supplied_code:
            return jsonify({"error": "Bootstrap code is required"}), 401
        store = app.config["ARENA_BOOTSTRAP_STORE"]
        now = _time.monotonic()
        matched_key = None
        for code_key in list(store.keys()):
            if store[code_key] < now:
                store.pop(code_key, None)
                continue
            if secrets.compare_digest(supplied_code, code_key):
                matched_key = code_key
        if matched_key is None:
            return jsonify({"error": "Invalid or expired bootstrap code"}), 401
        # Single-use consumption
        store.pop(matched_key, None)
        return jsonify({"token": token}), 200

    @app.after_request
    def _security_headers(response):
        nonce = getattr(g, "csp_nonce", "")
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'; object-src 'none'; img-src 'self' data:; "
            f"script-src 'self' 'nonce-{nonce}'; style-src 'self' 'nonce-{nonce}'; "
            "connect-src 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), payment=()"
        )
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.path != "/health":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(413)
    def _too_large(_error):
        return jsonify({"error": "Request body exceeds the Arena limit"}), 413

    @app.get("/")
    def index():
        return render_template_string(index_html, csp_nonce=g.csp_nonce)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/compare")
    def compare():
        data = _json_object()
        if data is None:
            return jsonify({"error": "A JSON object is required"}), 400
        try:
            prompt = _prompt(data.get("prompt"))
            models = _model_targets(data.get("models"))
            from llmswap.security import DataPolicy

            protected = DataPolicy(str(data.get("data_policy") or "balanced")).protect(
                prompt, destination="selected Arena providers"
            )
            if "text/event-stream" in request.headers.get("Accept", ""):
                return Response(
                    stream_comparison(
                        protected.text,
                        models,
                        timeout_seconds=app.config["ARENA_REQUEST_TIMEOUT_SECONDS"],
                    ),
                    mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no"},
                )
            results = compare_models(
                protected.text,
                models,
                timeout_seconds=app.config["ARENA_REQUEST_TIMEOUT_SECONDS"],
            )
            return jsonify(
                {
                    "prompt": protected.text,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "results": results,
                    "data_policy": protected.summary(),
                }
            )
        except Exception as error:
            from llmswap.exceptions import DataPolicyViolation

            if isinstance(error, DataPolicyViolation):
                return jsonify({"error": str(error), "blocked": True}), 422
            if isinstance(error, ArenaCapacityError):
                return jsonify({"error": str(error)}), 429
            if isinstance(error, ValueError):
                return jsonify({"error": str(error)}), 400
            return jsonify({"error": safe_error_string(error)}), 500

    @app.post("/best-answer")
    def best_answer():
        from llmswap.best_answer import CandidateAnswer, synthesize_best_answer
        from llmswap.exceptions import (
            BestAnswerError,
            CrossProviderSharingError,
            DataPolicyViolation,
        )
        from llmswap.security import DataPolicy
        from llmswap.web.models import resolve_model_target

        data = _json_object()
        if data is None:
            return jsonify({"error": "A JSON object is required"}), 400
        try:
            prompt = _prompt(data.get("prompt"))
            raw_candidates = data.get("candidates")
            if (
                not isinstance(raw_candidates, list)
                or not 2 <= len(raw_candidates) <= 5
            ):
                raise ValueError("Select between two and five answers")

            policy = DataPolicy(str(data.get("data_policy") or "balanced"))
            prompt = policy.protect(
                prompt, destination="Best Answer judge provider"
            ).text
            candidates = []
            total_chars = 0
            for index, item in enumerate(raw_candidates):
                if not isinstance(item, dict):
                    raise ValueError("Every candidate must be an object")
                target = item.get("target") or item.get("model")
                if not isinstance(target, str) or len(target) > MAX_MODEL_TARGET_CHARS:
                    raise ValueError("Every candidate needs a bounded model target")
                provider, model = resolve_model_target(target)
                content = item.get("response")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Every candidate needs a response")
                if len(content) > MAX_CANDIDATE_CHARS:
                    raise ValueError("A candidate response exceeds the Arena limit")
                total_chars += len(content)
                if total_chars > MAX_CANDIDATE_TOTAL_CHARS:
                    raise ValueError("Candidate responses exceed the Arena total limit")
                protected_content = policy.protect(
                    content, destination="Best Answer judge provider"
                ).text
                candidates.append(
                    CandidateAnswer(
                        label=chr(ord("A") + index),
                        provider=provider,
                        model=model,
                        content=protected_content,
                        latency=_bounded_nonnegative_number(
                            item.get("time"),
                            maximum=MAX_REPORTED_LATENCY_SECONDS,
                            field="Candidate latency",
                        ),
                        usage={
                            "total_tokens": _bounded_nonnegative_integer(
                                item.get("tokens"),
                                maximum=MAX_REPORTED_TOKENS,
                                field="Candidate token count",
                            )
                        },
                    )
                )

            judge_target = data.get("judge") or (
                f"{candidates[0].provider}:{candidates[0].model}"
            )
            if (
                not isinstance(judge_target, str)
                or len(judge_target) > MAX_MODEL_TARGET_CHARS
            ):
                raise ValueError("Judge target is invalid")
            judge_provider, judge_model = resolve_model_target(judge_target)
            allow_sharing = data.get("allow_cross_provider_sharing") is True
            if (
                any(item.provider != judge_provider for item in candidates)
                and not allow_sharing
            ):
                return (
                    jsonify(
                        {
                            "error": "Explicit consent is required before candidate "
                            "answers are sent to a judge on another provider."
                        }
                    ),
                    403,
                )

            result = synthesize_best_answer(
                primary_client=_OwnedJudgeDescriptor(judge_provider, judge_model),
                prompt=prompt,
                candidates=candidates,
                judge=f"{judge_provider}:{judge_model}",
                allow_cross_provider_sharing=allow_sharing,
                total_timeout_seconds=app.config["ARENA_REQUEST_TIMEOUT_SECONDS"],
            )
            return jsonify(result.to_dict())
        except DataPolicyViolation as error:
            return jsonify({"error": str(error), "blocked": True}), 422
        except CrossProviderSharingError as error:
            return jsonify({"error": str(error)}), 403
        except (AttributeError, TypeError, ValueError, BestAnswerError) as error:
            message = safe_error_string(error)
            status = (
                504
                if "deadline" in message.lower() or "timed out" in message.lower()
                else 400
            )
            return jsonify({"error": message}), status
        except Exception as error:
            return jsonify({"error": safe_error_string(error)}), 500

    @app.get("/api/workspaces")
    def workspace_list():
        try:
            return jsonify(list_workspaces())
        except Exception as error:
            return jsonify({"error": safe_error_string(error)}), 500

    @app.get("/api/provider-status")
    def provider_status():
        import os

        return jsonify(
            [
                {
                    "provider": name,
                    "configured": (
                        True
                        if spec.is_local
                        else any(
                            bool(os.getenv(key))
                            for key in get_provider_credential_env_keys(name)
                        )
                    ),
                    "model": spec.default_model,
                    "env_vars": list(get_provider_credential_env_keys(name)),
                    "local": spec.is_local,
                }
                for name, spec in PROVIDER_SPECS.items()
            ]
        )

    @app.post("/api/save-comparison")
    def save_comparison_route():
        data = _json_object()
        if data is None:
            return jsonify({"error": "A JSON object is required"}), 400
        workspace_name = data.get("workspace")
        if (
            not isinstance(workspace_name, str)
            or not workspace_name.strip()
            or len(workspace_name) > 256
        ):
            return jsonify({"error": "Workspace name is required"}), 400
        try:
            _prompt(data.get("prompt"))
            results = data.get("results")
            if not isinstance(results, list) or len(results) > MAX_ARENA_MODELS:
                raise ValueError("Comparison results are invalid")
            workspace = get_workspace(workspace_name.strip())
            if workspace is None:
                return jsonify({"error": "Workspace not found"}), 404
            path = save_comparison(workspace, data)
            if path is None:
                return jsonify({"error": "Comparison could not be saved"}), 500
            return jsonify({"success": True, "filename": Path(path).name}), 201
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except Exception as error:
            return jsonify({"error": safe_error_string(error)}), 500

    @app.get("/api/models")
    def get_models():
        try:
            from .models import get_available_models, get_featured_models

            return jsonify(
                {
                    "models": get_available_models(),
                    "featured": get_featured_models(),
                }
            )
        except Exception as error:
            return jsonify({"error": safe_error_string(error)}), 500

    return app


def stream_comparison(
    prompt: str,
    models: List[str],
    *,
    client_factory=None,
    timeout_seconds: float = DEFAULT_ARENA_TIMEOUT_SECONDS,
):
    """Encode bounded result-level comparison events as SSE."""

    completed = []
    try:
        for update in compare_models_streaming(
            prompt,
            models,
            client_factory=client_factory,
            timeout_seconds=timeout_seconds,
        ):
            if not update.get("error"):
                completed.append(update)
            yield f"data: {json.dumps(update, ensure_ascii=False)}\n\n"
    except ArenaCapacityError as error:
        yield "data: " + json.dumps(
            {"event": "error", "error": str(error)}, ensure_ascii=False
        ) + "\n\n"
    if completed:
        yield "data: " + json.dumps(
            {"event": "operational_rank", "data": detect_winner(completed)},
            ensure_ascii=False,
        ) + "\n\n"
    yield 'data: {"event": "complete"}\n\n'


def get_inline_template() -> str:
    """Minimal dependency-free fallback used only if the packaged template is absent."""

    return """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLMSwap Arena</title></head><body><main><h1>LLMSwap Arena</h1>
<p>The packaged Arena template is unavailable. Reinstall LLMSwap with the web extra.</p>
</main></body></html>"""


def start_server(host="127.0.0.1", port=5005, debug=False, open_browser=True):
    normalized_host = str(host).strip().lower()
    try:
        is_loopback = ipaddress.ip_address(normalized_host).is_loopback
    except ValueError:
        is_loopback = normalized_host == "localhost"
    if not is_loopback:
        raise ValueError("Arena may bind only to loopback")
    if debug:
        raise ValueError("Arena debug mode is disabled in release builds")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")

    access_token = secrets.token_urlsafe(32)
    bootstrap_code = secrets.token_urlsafe(24)
    app = create_app(access_token=access_token, bootstrap_code=bootstrap_code)
    arena_url = f"http://{host}:{port}/#bootstrap={bootstrap_code}"
    if open_browser:
        import threading

        def open_browser_delayed():
            import time

            time.sleep(1.5)
            webbrowser.open(arena_url)

        threading.Thread(target=open_browser_delayed, daemon=True).start()
    print("\nLLMSwap Arena starting...")
    print(f"Local: {arena_url}")
    print("\nPress Ctrl+C to stop\n")
    app.run(host=host, port=port, debug=False)
