"""Pydantic v2 domain schemas for the intent-extraction engine.

NOT a generic summarizer/keyword extractor. Provider (real OpenAI-compatible
LLM or offline mock) returns raw JSON; `parser.py` validates; `engine.py`
finalizes deterministic fields. One message may contain MULTIPLE intents.
`StructuredOutput` aliases `IntentExtractionResult`; `StructuredOutputError`
aliases `parser.ParseError`.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

__all__ = ["KNOWN_INTENTS", "SCHEMA_VERSION", "DateTimeInfo", "DateTimePrecision", "Entity", "EntityType", "Intent", "IntentExtractionResult", "Language", "ProcessingStatus", "ProviderExtraction", "StructuredOutput", "StructuredOutputError", "normalize_intent_id"]

SCHEMA_VERSION = "1.0"


class StructuredOutputError(ValueError):
    """Kept for backward compatibility; new code should use `parser.ParseError`."""


class Language(StrEnum):
    """Detected source language."""

    ENGLISH = "en"
    PERSIAN = "fa"
    OTHER = "other"
    UNKNOWN = "unknown"


class ProcessingStatus(StrEnum):
    """Overall processing status of a result."""

    OK = "ok"
    NEEDS_CLARIFICATION = "needs_clarification"
    PARTIAL = "partial"
    NO_INTENT = "no_intent"
    FAILED = "failed"


class EntityType(StrEnum):
    """Coarse, extensible entity category."""

    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    DATE = "date"
    TIME = "time"
    DATETIME = "datetime"
    NUMBER = "number"
    MONEY = "money"
    OTHER = "other"


class DateTimePrecision(StrEnum):
    UNKNOWN = "unknown"
    DATE = "date"
    DAYPART = "daypart"
    HOUR = "hour"
    MINUTE = "minute"
    SECOND = "second"


# Known normalized intent identifiers. `intent` is a normalized string, NOT a
# closed enum, so new intents are allowed; these are documented/conventional.
KNOWN_INTENTS = [
    "create_reminder",
    "tell_joke",
    "general_conversation",
    "answer_question",
    "unknown",
]

_INTENT_ID_RE = re.compile(r"[^a-z0-9]+")


def normalize_intent_id(value: object) -> str:
    """Normalize an intent id to lower snake_case; empty -> 'unknown'."""
    if not isinstance(value, str):
        return "unknown"
    s = value.strip().lower().replace("-", "_").replace(" ", "_")
    s = _INTENT_ID_RE.sub("_", s).strip("_")
    return s or "unknown"


class Entity(BaseModel):
    """A structured entity mentioned in the text (type, value, metadata)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    type: EntityType = EntityType.OTHER
    name: str | None = None  # display / original mention, e.g. "Ali" / "علی"
    value: JsonValue | None = None  # normalized value (ISO date, canonical name, number...)
    raw_text: str | None = None  # exact substring as written
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_some_content(self) -> Entity:
        if not self.name and self.value is None and not self.raw_text:
            raise ValueError("Entity needs at least one of `name`, `value`, or `raw_text`.")
        return self


class DateTimeInfo(BaseModel):
    """Normalized date/time + provenance + ambiguity. Never invents values."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    original_expression: str | None = None  # raw phrase as written (Persian/English)
    resolved_iso8601: str | None = None  # tz-aware ISO-8601, or null if unresolved
    is_resolved: bool = False
    timezone: str | None = None  # IANA tz name used, or null if unknown
    reference_datetime: str | None = None  # explicit reference used, or null
    ambiguous: bool = False
    ambiguity_reason: str | None = None
    missing: list[str] = Field(default_factory=list)  # e.g. ["time","timezone","am_pm"]
    precision: DateTimePrecision = DateTimePrecision.UNKNOWN

    @field_validator("resolved_iso8601")
    @classmethod
    def _validate_iso8601_tz_aware(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            parsed = datetime.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(f"resolved_iso8601 is not valid ISO-8601: {v!r}") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"resolved_iso8601 must be timezone-aware: {v!r}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> DateTimeInfo:
        if self.is_resolved and not self.resolved_iso8601:
            raise ValueError("is_resolved=true requires resolved_iso8601.")
        if not self.is_resolved and self.resolved_iso8601:
            raise ValueError("resolved_iso8601 set but is_resolved=false.")
        return self


class Intent(BaseModel):
    """One extracted user intention. Multiple may coexist in one message."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    intent: str = "unknown"  # normalized intent identifier, e.g. create_reminder
    task: str = ""  # concise description of the requested action
    entities: list[Entity] = Field(default_factory=list)
    datetime: DateTimeInfo | None = None  # normalized date/time when applicable
    parameters: dict[str, JsonValue] = Field(default_factory=dict)  # extra structured args
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)  # 0..1
    requires_clarification: bool = False
    clarification_question: str | None = None  # concise question when required
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, v: object) -> str:
        return normalize_intent_id(v)

    @field_validator("clarification_question", mode="before")
    @classmethod
    def _blank_question_to_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v


class ProviderExtraction(BaseModel):
    """Subset of the schema the provider must emit; engine fills the rest."""

    model_config = ConfigDict(extra="ignore")

    language: Language | None = None
    intents: list[Intent] = Field(default_factory=list)


class IntentExtractionResult(BaseModel):
    """Overall result returned by the engine."""

    model_config = ConfigDict(extra="ignore")

    original_input: str  # exact user input, unmodified
    language: Language = Language.UNKNOWN
    intents: list[Intent] = Field(default_factory=list)  # multiple preserved independently
    status: ProcessingStatus = ProcessingStatus.OK
    warnings: list[str] = Field(default_factory=list)  # unresolved info / issues
    reference_datetime: str | None = None  # explicit reference used for relative dates
    timezone: str | None = None  # explicit tz used; null if unknown
    provider: str = "unknown"  # which provider produced this (e.g. "mock", "openai", "kilo")
    model: str | None = None  # model identifier used by the provider, when known
    schema_version: str = SCHEMA_VERSION


# Backward-compatible alias for the previous name.
StructuredOutput = IntentExtractionResult
