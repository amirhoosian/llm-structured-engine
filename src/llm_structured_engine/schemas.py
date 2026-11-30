"""Pydantic v2 domain schemas for the intent-extraction engine.

NOT a generic summarizer/keyword extractor. Provider (real Kilo LLM or offline
mock) returns raw JSON; `parser.py` validates; `engine.py`
finalizes deterministic fields. One message may contain MULTIPLE intents.
`StructuredOutput` aliases `IntentExtractionResult`; `StructuredOutputError`
aliases `parser.ParseError`.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------------

def normalize_intent_id(value: object) -> str:
    """Normalize an intent id to lower snake_case; empty → 'unknown'."""
    if not isinstance(value, str):
        return "unknown"
    s = value.strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Language(StrEnum):
    ENGLISH = "en"
    PERSIAN = "fa"
    OTHER = "other"
    UNKNOWN = "unknown"

class ProcessingStatus(StrEnum):
    OK = "ok"
    NEEDS_CLARIFICATION = "needs_clarification"
    PARTIAL = "partial"
    NO_INTENT = "no_intent"
    FAILED = "failed"

class EntityType(StrEnum):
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

# ---------------------------------------------------------------------------
# Core data models
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0"

KNOWN_INTENTS = [
    "create_reminder",
    "create_task",
    "tell_joke",
    "general_conversation",
    "answer_question",
    "unknown",
]

class StructuredOutputError(ValueError):
    """Kept for backward compatibility; new code should use `parser.ParseError`."""

class Entity(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    type: EntityType = EntityType.OTHER
    name: str | None = None
    value: JsonValue | None = None
    raw_text: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_some_content(self) -> Entity:
        if not self.name and self.value is None and not self.raw_text:
            raise ValueError("Entity needs at least one of `name`, `value`, or `raw_text`.")
        return self

class DateTimeInfo(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    original_expression: str | None = None
    resolved_iso8601: str | None = None
    is_resolved: bool = False
    timezone: str | None = None
    reference_datetime: str | None = None
    ambiguous: bool = False
    ambiguity_reason: str | None = None
    missing: list[str] = Field(default_factory=list)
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
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    intent: str = "unknown"
    task: str = ""
    entities: list[Entity] = Field(default_factory=list)
    datetime: DateTimeInfo | None = None
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    requires_clarification: bool = False
    clarification_question: str | None = None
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
    model_config = ConfigDict(extra="ignore")

    language: Language | None = None
    intents: list[Intent] = Field(default_factory=list)

class IntentExtractionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    original_input: str
    language: Language = Language.UNKNOWN
    intents: list[Intent] = Field(default_factory=list)
    status: ProcessingStatus = ProcessingStatus.OK
    warnings: list[str] = Field(default_factory=list)
    reference_datetime: str | None = None
    timezone: str | None = None
    provider: str = "unknown"
    model: str | None = None
    schema_version: str = SCHEMA_VERSION

# Alias for backward compatibility
StructuredOutput = IntentExtractionResult

class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str

class TextGenerationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    provider: str = "unknown"
    model: str | None = None
    usage: dict[str, int] | None = None

# Exported symbols – sorted alphabetically
__all__ = [
    "KNOWN_INTENTS",
    "SCHEMA_VERSION",
    "ChatTurn",
    "DateTimeInfo",
    "DateTimePrecision",
    "Entity",
    "EntityType",
    "Intent",
    "IntentExtractionResult",
    "Language",
    "ProcessingStatus",
    "ProviderExtraction",
    "StructuredOutput",
    "StructuredOutputError",
    "TextGenerationResult",
    "normalize_intent_id",
]
