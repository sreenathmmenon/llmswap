import json
import logging
import os
import subprocess
import sys

from llmswap.logging_handler import LLMLogger


def test_loggers_do_not_remove_host_or_each_others_handlers(tmp_path):
    host = logging.getLogger("llmswap")
    original = list(host.handlers)
    sentinel = logging.NullHandler()
    host.addHandler(sentinel)
    first = LLMLogger(str(tmp_path / "one.log"))
    second = LLMLogger(str(tmp_path / "two.log"))
    try:
        assert sentinel in host.handlers
        assert first.logger is not second.logger
        assert len(first.logger.handlers) == 1
        assert len(second.logger.handlers) == 1
    finally:
        first.close()
        second.close()
        host.handlers[:] = original


def test_logger_close_is_idempotent(tmp_path):
    logger = LLMLogger(str(tmp_path / "client.log"))
    logger.close()
    logger.close()
    assert logger.logger.handlers == []


def test_metadata_cannot_overwrite_reserved_audit_fields(tmp_path):
    path = tmp_path / "client.log"
    logger = LLMLogger(str(path))
    try:
        logger.log_request(
            provider="openai",
            model="model",
            prompt_length=10,
            metadata={"type": "forged", "provider": "attacker", "trace": "ok"},
        )
    finally:
        logger.close()

    record = json.loads(path.read_text().split(" - ", 3)[-1])
    assert record["type"] == "request"
    assert record["provider"] == "openai"
    assert record["metadata"] == {
        "type": "forged",
        "provider": "attacker",
        "trace": "ok",
    }


def test_import_does_not_set_host_grpc_logging_environment(tmp_path):
    environment = os.environ.copy()
    environment.pop("GRPC_VERBOSITY", None)
    environment.pop("GLOG_minloglevel", None)
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, llmswap; "
            "print(os.getenv('GRPC_VERBOSITY'), os.getenv('GLOG_minloglevel'))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert process.stdout.strip() == "None None"


def test_documented_exception_types_are_public():
    import llmswap

    for name in (
        "RateLimitError",
        "AuthenticationError",
        "TimeoutError",
        "InvalidRequestError",
        "QuotaExceededError",
    ):
        assert getattr(llmswap, name).__name__ == name
