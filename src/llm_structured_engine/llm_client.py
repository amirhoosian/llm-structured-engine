"""Provider factory.

``build_provider(config)`` constructs the configured provider. Only two
providers are supported: the offline ``mock`` provider and the real ``kilo``
HTTP provider. Construction never performs a network request.
"""

from __future__ import annotations

from .config import Config
from .mock_provider import MockProvider
from .provider import ChatMessage, Provider, ProviderError

__all__ = [
    "ChatMessage",
    "Provider",
    "ProviderError",
    "build_provider",
]


def build_provider(config: Config, *, mock_response: str | None = None) -> Provider:
    """Construct the configured provider. No network at construction time."""
    if config.provider == "mock":
        return MockProvider(default_response=mock_response or config.mock_response)
    if config.provider == "kilo":
        # Imported lazily so the mock-only/offline install does not require httpx.
        try:
            from .kilo_provider import KiloProvider
        except ImportError as exc:  # httpx is the optional `kilo` extra
            raise ProviderError(
                "The kilo provider requires httpx. Install it with "
                "`uv sync --extra kilo` (or `uv add httpx`)."
            ) from exc

        return KiloProvider(
            api_key=config.kilo_api_key,
            base_url=config.kilo_base_url,
            model=config.kilo_model,
            temperature=config.temperature,
            timeout=config.timeout,
            json_mode=config.json_mode,
        )
    raise ProviderError(f"Unknown provider {config.provider!r}; choose one of mock, kilo.")
