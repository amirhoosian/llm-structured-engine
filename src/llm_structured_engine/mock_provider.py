"""Deterministic offline mock provider — API-key-free development.

NOT a real LLM. It never inspects meaning; it returns controlled responses:
  - `responder`: callable(messages) -> raw string
  - `responses`: queue of raw strings (popped FIFO); or a single string
  - `default_response`: used when nothing else matches; else a safe minimal
    schema-valid payload (no invented intents/entities/dates)
Every call is recorded in `.calls`. Results are labeled provider="mock" by the
engine; nothing claims these came from a real LLM.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Self

from .provider import ChatMessage

__all__ = ["MockProvider"]

Responder = Callable[[list[ChatMessage]], str]

_SAFE_DEFAULT = json.dumps({"language": None, "intents": []}, ensure_ascii=False)


class MockProvider:
    """Deterministic provider for offline dev + tests."""

    name = "mock"

    def __init__(
        self,
        responses: list[str] | str | None = None,
        responder: Responder | None = None,
        default_response: str | None = None,
    ) -> None:
        self._queue: list[str] = []
        if isinstance(responses, str):
            self._queue = [responses]
        elif responses:
            self._queue = list(responses)
        self._responder = responder
        self._default = default_response
        self.calls: list[list[ChatMessage]] = []
        self.last_usage: dict[str, int] | None = None

    def complete(self, messages: list[ChatMessage], *, json_mode: bool | None = None) -> str:
        self.calls.append([dict(m) for m in messages])  # type: ignore[misc]
        if self._responder is not None:
            return self._responder(messages)
        if self._queue:
            return self._queue.pop(0)
        if self._default is not None:
            return self._default
        return _SAFE_DEFAULT

    def close(self) -> None:
        """No-op for the stateless offline mock provider."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
