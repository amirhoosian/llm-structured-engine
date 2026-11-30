"""Central AI task execution APIs (general chat, summarization, translation)."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Literal

from .engine import EngineError
from .provider import ChatMessage, Provider, ProviderError
from .schemas import ChatTurn, TextGenerationResult

__all__ = [
    "generate_chat",
    "summarize_text",
    "translate_text",
]

SummarizeStyle = Literal["short", "detailed", "bullets"]

_SUMMARIZE_INSTRUCTIONS: dict[str, str] = {
    "short": "در حداکثر ۳ جمله خلاصه کن.",
    "detailed": "به‌صورت کامل و بخش‌بخش خلاصه کن.",
    "bullets": "به‌صورت فهرست نکات کلیدی خلاصه کن.",
}


def _complete_plain_text(provider: Provider, messages: list[ChatMessage]) -> str:
    """Call provider.complete with json_mode=False when the provider supports it."""
    sig = inspect.signature(provider.complete)
    if "json_mode" in sig.parameters:
        return provider.complete(messages, json_mode=False)  # type: ignore[call-arg]
    return provider.complete(messages)


def _run_text_task(provider: Provider, messages: list[ChatMessage]) -> TextGenerationResult:
    try:
        raw = _complete_plain_text(provider, messages)
    except ProviderError as exc:
        raise EngineError(f"Provider failed: {exc}") from exc

    text = (raw or "").strip()
    if not text:
        raise EngineError("Provider returned an empty response.")

    return TextGenerationResult(
        text=text,
        provider=provider.name,
        model=getattr(provider, "model", None),
        usage=getattr(provider, "last_usage", None),
    )


def generate_chat(
    messages: Sequence[ChatTurn | ChatMessage],
    provider: Provider,
) -> TextGenerationResult:
    """Run a general chat / question-answering completion via the configured provider."""
    if not messages:
        raise EngineError("Chat messages cannot be empty.")

    payload: list[ChatMessage] = []
    for item in messages:
        if isinstance(item, ChatTurn):
            payload.append({"role": item.role, "content": item.content})
        else:
            payload.append({"role": str(item["role"]), "content": str(item["content"])})
    return _run_text_task(provider, payload)


def summarize_text(
    text: str,
    provider: Provider,
    *,
    style: SummarizeStyle = "short",
) -> TextGenerationResult:
    """Summarize natural-language text in the same language as the input."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise EngineError("Input text for summarization is empty.")

    instruction = _SUMMARIZE_INSTRUCTIONS.get(style, _SUMMARIZE_INSTRUCTIONS["short"])
    system = (
        "You are a study assistant for Persian students. "
        "Summarise the user's text faithfully. "
        f"Reply in the same language as the text. {instruction}"
    )
    messages: list[ChatMessage] = [
        {"role": "system", "content": system},
        {"role": "user", "content": cleaned},
    ]
    return _run_text_task(provider, messages)


def translate_text(
    text: str,
    target_language: str,
    provider: Provider,
    *,
    target_label: str | None = None,
) -> TextGenerationResult:
    """Translate text into the requested target language."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise EngineError("Input text for translation is empty.")
    code = (target_language or "").strip()
    if not code:
        raise EngineError("Target language cannot be empty.")

    label = (target_label or code).strip()
    system = (
        f"You are a professional translator. Translate the user's text into {label} "
        f"({code}). Keep the meaning, tone and formatting. Reply with the translation only."
    )
    messages: list[ChatMessage] = [
        {"role": "system", "content": system},
        {"role": "user", "content": cleaned},
    ]
    return _run_text_task(provider, messages)
