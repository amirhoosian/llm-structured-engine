"""Provider abstraction (sync; no async mixing).

`Provider.complete(messages) -> raw string`. Two implementations:
  - `OpenAICompatibleProvider` (real LLM; OpenAI-compatible HTTP API)
  - `MockProvider` (deterministic offline fake; NOT a real LLM)
Core engine depends only on this protocol; swap providers without rewrites.
"""

from __future__ import annotations

from typing import Protocol, TypedDict, runtime_checkable

__all__ = ["PROVIDER_NAMES", "ChatMessage", "Provider", "ProviderError"]

PROVIDER_NAMES = ("mock", "openai", "kilo")


class ChatMessage(TypedDict):
    """OpenAI-style chat message."""

    role: str  # "system" | "user" | "assistant"
    content: str


class ProviderError(RuntimeError):
    """Raised when a provider request fails or returns an unusable response."""


@runtime_checkable
class Provider(Protocol):
    """Interface every provider implements. `name` identifies the provider."""

    name: str

    def complete(self, messages: list[ChatMessage]) -> str:
        """Send chat messages, return raw assistant text. Raise ProviderError on failure."""
        ...
