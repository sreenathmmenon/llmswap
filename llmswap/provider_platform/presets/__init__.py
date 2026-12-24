"""Internal declarative presets for existing provider deployments."""

from .builtins import (
    BUILTIN_OPENAI_COMPATIBLE_PRESETS,
    OpenAICompatiblePreset,
    get_openai_compatible_preset,
)

__all__ = [
    "BUILTIN_OPENAI_COMPATIBLE_PRESETS",
    "OpenAICompatiblePreset",
    "get_openai_compatible_preset",
]
