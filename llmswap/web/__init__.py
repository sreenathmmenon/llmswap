"""
LLMSwap Web UI Module

Provides a local web interface for comparing model responses side-by-side.
Requires optional dependencies: pip install llmswap[web]

Copyright (c) 2025 Sreenath M Menon
Licensed under the MIT License
"""

# Check if Flask is available
from importlib.util import find_spec

WEB_AVAILABLE = find_spec("flask") is not None

__all__ = ["WEB_AVAILABLE"]

if WEB_AVAILABLE:
    from .app import create_app as create_app
    from .app import start_server as start_server

    __all__.extend(["create_app", "start_server"])
