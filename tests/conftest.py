import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Mock environment variables for testing"""
    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "COHERE_API_KEY",
        "PERPLEXITY_API_KEY",
        "WATSONX_API_KEY",
        "WATSONX_PROJECT_ID",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "SARVAM_API_KEY",
        "OLLAMA_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def setup_anthropic_env(monkeypatch):
    """Setup Anthropic environment"""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a" * 32)


@pytest.fixture
def setup_openai_env(monkeypatch):
    """Setup OpenAI environment"""
    monkeypatch.setenv("OPENAI_API_KEY", "o" * 32)


@pytest.fixture
def setup_gemini_env(monkeypatch):
    """Setup Gemini environment"""
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)


# Web UI test fixtures


@pytest.fixture
def temp_workspace_dir():
    """Create temporary workspace directory for testing"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_llm_client():
    """Mock LLMClient for web tests"""
    client = Mock()
    client.query = Mock(return_value="Mock response from model")
    client.query_stream = Mock(return_value=iter(["chunk1", "chunk2"]))
    client.get_current_provider = Mock(return_value="openai")
    client.list_available_providers = Mock(return_value=["openai", "anthropic"])
    return client


@pytest.fixture
def mock_workspace():
    """Mock Workspace for web tests"""
    workspace = Mock()
    workspace.name = "test-workspace"
    workspace.path = Path("/tmp/test-workspace")
    workspace.log_interaction = Mock()
    workspace.get_journal = Mock(return_value=[])
    workspace.get_stats = Mock(
        return_value={"total_queries": 10, "total_cost": 0.05, "comparisons": 3}
    )
    return workspace


@pytest.fixture
def sample_comparison_data():
    """Sample comparison data for testing"""
    return {
        "prompt": "What is 2+2?",
        "timestamp": "2024-10-05T10:00:00",
        "results": [
            {
                "model": "gpt-4",
                "response": "2+2 equals 4.",
                "time": 1.23,
                "tokens": 8,
                "cost": 0.002,
            },
            {
                "model": "claude-3-5-sonnet-20241022",
                "response": "The answer is 4.",
                "time": 1.15,
                "tokens": 7,
                "cost": 0.0015,
            },
        ],
    }
