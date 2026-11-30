"""Public API for llm-structured-engine."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .config import PROVIDER_NAMES, Config, ConfigError
from .engine import EngineError, extract_intents, extract_structured
from .llm_client import build_provider
from .mock_provider import MockProvider
from .parser import ParseError, parse_structured_output
from .provider import ChatMessage, Provider, ProviderError
from .schemas import (
    KNOWN_INTENTS,
    SCHEMA_VERSION,
    ChatTurn,
    DateTimeInfo,
    DateTimePrecision,
    Entity,
    EntityType,
    Intent,
    IntentExtractionResult,
    Language,
    ProcessingStatus,
    StructuredOutput,
    StructuredOutputError,
    TextGenerationResult,
)
from .tasks import generate_chat, summarize_text, translate_text

try:
    __version__ = version("llm-structured-engine")
except PackageNotFoundError:  # source checkout without installed distribution metadata
    __version__ = "0.2.0"

__all__ = [
    "KNOWN_INTENTS",
    "PROVIDER_NAMES",
    "SCHEMA_VERSION",
    "ChatMessage",
    "ChatTurn",
    "Config",
    "ConfigError",
    "DateTimeInfo",
    "DateTimePrecision",
    "EngineError",
    "Entity",
    "EntityType",
    "Intent",
    "IntentExtractionResult",
    "Language",
    "MockProvider",
    "ParseError",
    "ProcessingStatus",
    "Provider",
    "ProviderError",
    "StructuredOutput",
    "StructuredOutputError",
    "TextGenerationResult",
    "__version__",
    "build_provider",
    "extract_intents",
    "extract_structured",
    "generate_chat",
    "parse_structured_output",
    "summarize_text",
    "translate_text",
]


def __getattr__(name: str):
    """Lazily expose KiloProvider so the mock-only install does not require httpx."""
    if name == "KiloProvider":
        try:
            from .kilo_provider import KiloProvider
        except ImportError as exc:
            raise ImportError(
                "KiloProvider requires the optional 'kilo' extra (httpx). "
                "Install it with `uv sync --extra kilo`."
            ) from exc

        return KiloProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
