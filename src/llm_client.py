"""Backward-compatible facade over the provider abstraction.

Original name `LLMClient` is kept as an alias of `OpenAICompatibleProvider`;
`LLMError` aliases `ProviderError`. New code should use `provider.Provider`.
`build_provider(config)` constructs the configured provider (mock|openai|kilo).
"""

from __future__ import annotations

from config import Config
from mock_provider import MockProvider
from openai_provider import OpenAICompatibleProvider
from provider import ChatMessage, Provider, ProviderError

__all__ = [
    "ChatMessage",
    "LLMClient",
    "LLMError",
    "MockProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "build_provider",
]

# Backward-compatible aliases.
LLMClient = OpenAICompatibleProvider
LLMError = ProviderError


def build_provider(config: Config, *, mock_response: str | None = None) -> Provider:
    """Construct the configured provider. No network at construction time."""
    if config.provider == "mock":
        return MockProvider(default_response=mock_response or config.mock_response)
    if config.provider == "openai":
        return OpenAICompatibleProvider(
            api_key=config.api_key, base_url=config.base_url, model=config.model,
            temperature=config.temperature, timeout=config.timeout, json_mode=config.json_mode,
            name="openai", api_key_env="OPENAI_API_KEY", model_env="OPENAI_MODEL",
        )
    if config.provider == "kilo":
        # Kilo Gateway — OpenAI-compatible. Credentials/model from .env; nothing hardcoded.
        return OpenAICompatibleProvider(
            api_key=config.kilo_api_key, base_url=config.kilo_base_url, model=config.kilo_model,
            temperature=config.temperature, timeout=config.timeout, json_mode=config.json_mode,
            name="kilo", api_key_env="KILO_API_KEY", model_env="KILO_MODEL",
        )
    raise ProviderError(f"Unknown provider {config.provider!r}; choose one of mock, openai, kilo.")
