"""Regression tests for security-sensitive maintenance utilities and examples."""

import importlib.util
import os
import stat
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path

from llmswap.environment import load_customer_env
from llmswap.private_storage import atomic_write_text, ensure_private_dir

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        loader=SourceFileLoader(name, str(path)) if not path.suffix else None,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_customer_env_loads_only_supported_values_with_export_precedence(tmp_path):
    project = tmp_path / "project"
    home = tmp_path / "home"
    project.mkdir()
    home.mkdir()
    (project / ".env").write_text(
        "OPENAI_API_KEY=project-key\n"
        "ANTHROPIC_API_KEY=project-anthropic\n"
        "WATSONX_PROJECT_ID=project-id\n"
        "WATSONX_URL=https://project.invalid\n"
        "OPENAI_BASE_URL=https://project.invalid\n"
        "HTTPS_PROXY=https://project.invalid\n"
        "EDITOR=project-editor\n"
        "BROWSER=project-browser\n",
        encoding="utf-8",
    )
    (home / ".env").write_text(
        "OPENAI_API_KEY=home-key\n"
        "GEMINI_API_KEY=home-gemini\n"
        "WATSONX_URL=https://trusted.example\n"
        "OLLAMA_HOST=http://127.0.0.1:11434\n"
        "EDITOR=home-editor\n",
        encoding="utf-8",
    )
    environ = {"OPENAI_API_KEY": "exported-key", "EDITOR": "exported-editor"}

    loaded = load_customer_env(project_dir=project, home_dir=home, environ=environ)

    assert loaded == [str(project / ".env"), str(home / ".env")]
    assert environ["OPENAI_API_KEY"] == "exported-key"
    assert environ["ANTHROPIC_API_KEY"] == "project-anthropic"
    assert environ["GEMINI_API_KEY"] == "home-gemini"
    assert environ["WATSONX_PROJECT_ID"] == "project-id"
    assert environ["WATSONX_URL"] == "https://trusted.example"
    assert environ["OLLAMA_HOST"] == "http://127.0.0.1:11434"
    assert environ["EDITOR"] == "exported-editor"
    assert "OPENAI_BASE_URL" not in environ
    assert "HTTPS_PROXY" not in environ
    assert "BROWSER" not in environ


def test_home_env_receives_home_allowlist_when_home_is_the_working_directory(
    tmp_path,
):
    (tmp_path / ".env").write_text(
        "WATSONX_URL=https://trusted.example\n", encoding="utf-8"
    )
    environ = {}

    loaded = load_customer_env(project_dir=tmp_path, home_dir=tmp_path, environ=environ)

    assert loaded == [str(tmp_path / ".env")]
    assert environ["WATSONX_URL"] == "https://trusted.example"


def test_pdf_calculator_supports_bounded_arithmetic_and_rejects_calls(monkeypatch):
    chromadb = types.ModuleType("chromadb")
    chromadb.Client = object
    utilities = types.ModuleType("chromadb.utils")
    utilities.embedding_functions = types.SimpleNamespace()
    pypdf = types.ModuleType("PyPDF2")
    pypdf.PdfReader = object
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.utils", utilities)
    monkeypatch.setitem(sys.modules, "PyPDF2", pypdf)
    module = _load_module(
        "pdf_revenue_comparison_for_test",
        REPOSITORY_ROOT / "examples" / "pdf_revenue_comparison.py",
    )

    assert (
        module.evaluate_arithmetic("(125.6 - 112.3) / 112.3 * 100")
        == (125.6 - 112.3) / 112.3 * 100
    )
    assert module.evaluate_arithmetic("-3 + 2 ** 4") == 13
    assert module.calculate("round(1.5)").startswith("Error calculating:")
    assert module.calculate("2 ** 100").startswith("Error calculating:")


def test_database_example_uses_private_unique_temporary_files():
    module = _load_module(
        "database_query_example_for_test",
        REPOSITORY_ROOT / "examples" / "02_database_query.py",
    )
    paths = [Path(module.setup_demo_database()), Path(module.setup_demo_database())]
    try:
        assert paths[0] != paths[1]
        assert all(path.is_file() for path in paths)
        if os.name != "nt":
            assert all(stat.S_IMODE(path.stat().st_mode) & 0o077 == 0 for path in paths)
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


def test_private_storage_enforces_directory_and_file_modes(tmp_path):
    directory = tmp_path / "private"
    directory.mkdir(mode=0o755)

    ensure_private_dir(directory)
    destination = atomic_write_text(directory / "report.json", "first\n")
    atomic_write_text(destination, "second\n")

    assert destination.read_text(encoding="utf-8") == "second\n"
    if os.name != "nt":
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_private_storage_fails_closed_when_temp_mode_cannot_be_enforced(
    tmp_path, monkeypatch
):
    if os.name == "nt":
        return
    import llmswap.private_storage as private_storage

    directory = ensure_private_dir(tmp_path / "private")
    destination = directory / "report.json"
    real_chmod = private_storage.os.chmod

    def fail_for_temporary(path, mode):
        if str(path).endswith(".tmp"):
            raise PermissionError("injected chmod failure")
        return real_chmod(path, mode)

    monkeypatch.setattr(private_storage.os, "chmod", fail_for_temporary)
    try:
        atomic_write_text(destination, "must not be published")
    except PermissionError:
        pass
    else:
        raise AssertionError("private write did not fail closed")

    assert not destination.exists()
    assert list(directory.iterdir()) == []


def test_enterprise_evaluation_is_inert_without_explicit_live_confirmation(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    before = dict(os.environ)
    module = _load_module(
        "enterprise_evaluation_for_test",
        REPOSITORY_ROOT / "enterprise_evaluation.py",
    )

    assert module.main([]) == 2
    assert dict(os.environ) == before
    assert list(tmp_path.iterdir()) == []
    assert "No checks run" in capsys.readouterr().err


def test_v6_release_packaging_metadata_and_py_typed():
    import llmswap

    project = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version_file = (REPOSITORY_ROOT / "llmswap" / "_version.py").read_text(
        encoding="utf-8"
    )

    assert 'dynamic = ["version"]' in project
    assert f'__version__ = "{llmswap.__version__}"' in version_file
    assert 'requires-python = ">=3.11"' in project
    assert "Typing :: Typed" in project
    assert (REPOSITORY_ROOT / "llmswap" / "py.typed").is_file()


def test_every_shipped_example_imports_without_credentials_or_client_creation(
    monkeypatch,
):
    import llmswap

    class NoImportTimeClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("example constructed a provider client during import")

    monkeypatch.setattr(llmswap, "LLMClient", NoImportTimeClient)
    monkeypatch.setattr(llmswap, "AsyncLLMClient", NoImportTimeClient)
    for key in tuple(os.environ):
        if key.endswith("_API_KEY") or key in {"GOOGLE_API_KEY", "WATSONX_PROJECT_ID"}:
            monkeypatch.delenv(key, raising=False)

    paths = sorted((REPOSITORY_ROOT / "examples").rglob("*.py"))
    paths.append(REPOSITORY_ROOT / "examples" / "ask")
    for index, path in enumerate(paths):
        _load_module(f"llmswap_shipped_example_{index}", path)


def test_shipped_examples_do_not_bypass_the_safe_environment_loader():
    paths = sorted((REPOSITORY_ROOT / "examples").rglob("*.py"))
    paths.append(REPOSITORY_ROOT / "examples" / "ask")
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert "load_dotenv" not in source, path


def test_extensionless_ask_example_is_executable_and_examples_compile():
    ask = REPOSITORY_ROOT / "examples" / "ask"
    if os.name != "nt":
        assert stat.S_IMODE(ask.stat().st_mode) & stat.S_IXUSR
    paths = sorted((REPOSITORY_ROOT / "examples").rglob("*.py")) + [ask]
    for path in paths:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_examples_do_not_pass_unsupported_chat_keyword_arguments():
    import ast
    import inspect

    from llmswap import LLMClient

    allowed = set(inspect.signature(LLMClient.chat).parameters)
    for path in sorted((REPOSITORY_ROOT / "examples").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "chat"
            ):
                unsupported = {
                    keyword.arg
                    for keyword in node.keywords
                    if keyword.arg is not None and keyword.arg not in allowed
                }
                assert not unsupported, f"{path}: unsupported chat kwargs {unsupported}"
