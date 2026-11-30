"""Intent-extraction orchestration (sync).

Pipeline:
  validate+normalize input -> resolve reference datetime + timezone ->
  detect language -> build prompt -> provider.complete ->
  parse + Pydantic-validate -> deterministic finalize (datetime resolution,
  no-invention safeguards, clarification, multiple intents) -> result.
Provider is injected (mock|kilo); engine never pretends mock == real LLM.
"""

from __future__ import annotations

import unicodedata
from datetime import datetime

from .datetime_utils import parse_reference_datetime, resolve_datetime, resolve_timezone
from .language import detect_language
from .parser import parse_provider_extraction
from .prompts import build_messages
from .provider import Provider, ProviderError
from .schemas import (
    DateTimeInfo,
    Intent,
    IntentExtractionResult,
    Language,
    ProcessingStatus,
)

__all__ = ["EngineError", "extract_intents", "extract_structured"]


class EngineError(ValueError):
    """Raised on invalid input or provider/processing failure."""


def extract_intents(
    text: str,
    provider: Provider,
    *,
    reference_datetime: str | datetime | None = None,
    timezone: str | None = None,
    language: Language | None = None,
) -> IntentExtractionResult:
    """Convert natural-language `text` into a validated `IntentExtractionResult`."""
    original_input = _validate_input(text)
    normalized = unicodedata.normalize("NFC", original_input).strip()

    detected = language or detect_language(normalized)

    ref_original = _reference_string(reference_datetime)
    reference_dt = parse_reference_datetime(reference_datetime, timezone)
    tz, tzname = resolve_timezone(timezone, reference_dt)
    warnings: list[str] = []

    if timezone is not None and tz is None:
        warnings.append(f"Unknown/invalid timezone {timezone!r}; datetime left unresolved (not assumed).")
    if reference_datetime is not None and reference_dt is None:
        warnings.append("Could not parse reference_datetime; relative dates left unresolved.")
    if reference_dt is None and tz is None and timezone is None:
        warnings.append("No explicit reference datetime + timezone; relative dates cannot be resolved.")

    messages = build_messages(
        normalized, reference_datetime=ref_original or (reference_dt.isoformat() if reference_dt else None),
        timezone=tzname, language=detected,
    )

    try:
        raw = provider.complete(messages)
    except ProviderError as exc:
        raise EngineError(f"Provider failed: {exc}") from exc

    extraction = parse_provider_extraction(raw)  # raises ParseError on malformed output

    intents = [
        _finalize(i, reference_dt=reference_dt, reference_original=ref_original,
                  timezone=timezone, language=detected)
        for i in extraction.intents
    ]

    if provider.name == "mock":
        warnings.append("Provider is 'mock' (offline); results are NOT from a real LLM.")

    status = _status(intents)
    return IntentExtractionResult(
        original_input=original_input,
        language=extraction.language or detected,
        intents=intents,
        status=status,
        warnings=warnings + [w for i in intents for w in i.warnings],
        reference_datetime=(reference_dt.isoformat() if reference_dt else None),
        timezone=tzname,
        provider=provider.name,
        model=getattr(provider, "model", None),
    )


# Backward-compatible alias.
extract_structured = extract_intents


def _validate_input(text: object) -> str:
    if not isinstance(text, str):
        raise EngineError(f"Input must be a string, got {type(text).__name__}.")
    if not text.strip():
        raise EngineError("Input text is empty or whitespace-only.")
    if text.strip("\x00").strip() == "":
        raise EngineError("Input contains only NUL characters.")
    return text


def _reference_string(value: str | datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value).strip()


def _finalize(
    intent: Intent, *, reference_dt: datetime | None, reference_original: str | None,
    timezone: str | None, language: Language,
) -> Intent:
    """Deterministic post-processing; never fabricates task/datetime."""
    if intent.datetime is None:
        dt_info = None
    elif intent.datetime.original_expression:
        dt_info = resolve_datetime(
            intent.datetime.original_expression, reference_datetime=reference_dt, timezone=timezone
        )
    else:
        dt_info = DateTimeInfo(missing=["datetime"])

    missing = list(intent.missing_fields)
    is_reminder = intent.intent == "create_reminder"

    if is_reminder:
        if not intent.task.strip():
            missing.append("task")
        if dt_info is None or not dt_info.is_resolved:
            missing += (dt_info.missing if dt_info else ["datetime"])

    if dt_info is not None and not dt_info.is_resolved and dt_info.missing:
        missing += dt_info.missing

    missing = _dedup(missing)
    requires = intent.requires_clarification or bool(missing)
    question = intent.clarification_question
    if requires and not question:
        question = _default_question(intent.intent, missing, language)

    return intent.model_copy(update={
        "datetime": dt_info,
        "missing_fields": missing,
        "requires_clarification": requires,
        "clarification_question": question if requires else None,
    })


def _default_question(intent: str, missing: list[str], language: Language) -> str:
    fa = language == Language.PERSIAN
    items = ", ".join(missing) if missing else ("more detail" if not fa else "اطلاعات بیشتر")
    if intent == "create_reminder" and "task" in missing and len(missing) == 1:
        return "چه چیزی باید یادآوری شود؟" if fa else "What should I remind you about?"
    if intent == "create_reminder":
        return (f"لطفاً این موارد را مشخص کنید: {items}." if fa else f"Please specify: {items}.")
    return (f"لطفاً این موارد را مشخص کنید: {items}." if fa else f"Please specify: {items}.")


def _dedup(items: list[str]) -> list[str]:
    return sorted({i for i in items if i})


def _status(intents: list[Intent]) -> ProcessingStatus:
    if not intents:
        return ProcessingStatus.NO_INTENT
    if any(i.requires_clarification for i in intents):
        return ProcessingStatus.NEEDS_CLARIFICATION
    if any(i.warnings for i in intents):
        return ProcessingStatus.PARTIAL
    return ProcessingStatus.OK
