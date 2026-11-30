"""Provider abstraction (sync; no async mixing).

``Provider.complete(messages) -> raw string``. Two implementations:
  - :class:`~llm_structured_engine.kilo_provider.KiloProvider` (real LLM over HTTP)
  - :class:`~llm_structured_engine.mock_provider.MockProvider` (deterministic offline fake)

The core engine depends only on this protocol, so providers can be swapped
without rewriting orchestration, parsing, validation, or finalization.
"""

from __future__ import annotations

from typing import Protocol, TypedDict, runtime_checkable

__all__ = ["ChatMessage", "Provider", "ProviderError"]


class ChatMessage(TypedDict):
    """Chat message in the common role/content shape."""

    role: str  # "system" | "user" | "assistant"
    content: str


class ProviderError(RuntimeError):
    """Raised when a provider request fails or returns an unusable response."""


@runtime_checkable
class Provider(Protocol):
    """Interface every provider implements. `name` identifies the provider."""

    name: str

    def complete(self, messages: list[ChatMessage], *, json_mode: bool | None = None) -> str:
        """Send chat messages, return raw assistant text. Raise ProviderError on failure."""
        ...

    def close(self) -> None:
        """Release provider resources. No-op for stateless providers. No network request."""
        ...
