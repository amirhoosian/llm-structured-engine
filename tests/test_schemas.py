"""Tests for the Pydantic v2 intent-extraction schemas (no network)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_structured_engine.schemas import (
    DateTimeInfo,
    Entity,
    EntityType,
    Intent,
    IntentExtractionResult,
    Language,
    ProcessingStatus,
    ProviderExtraction,
    StructuredOutput,
    normalize_intent_id,
)


def test_intent_defaults_and_normalization() -> None:
    i = Intent(intent="Create Reminder", task="x")  # type: ignore[arg-type]
    assert i.intent == "create_reminder"
    assert i.confidence == 0.0
    assert i.requires_clarification is False
    assert i.clarification_question is None
    assert i.entities == [] and i.parameters == {} and i.missing_fields == [] and i.warnings == []


@pytest.mark.parametrize("raw,expected", [
    ("Create-Reminder", "create_reminder"), ("TELL JOKE", "tell_joke"),
    ("", "unknown"), ("  ", "unknown"), ("send__email", "send_email"), (None, "unknown"), (123, "unknown"),
])
def test_normalize_intent_id(raw: object, expected: str) -> None:
    assert normalize_intent_id(raw) == expected


def test_unknown_intent_id_allowed_but_normalized() -> None:
    assert Intent(intent="schedule_meeting").intent == "schedule_meeting"


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2, -1, "high", float("nan")])
def test_confidence_range_and_type_rejected(bad: object) -> None:
    with pytest.raises(ValidationError):
        Intent(intent="x", confidence=bad)  # type: ignore[arg-type]


def test_confidence_bounds_inclusive() -> None:
    assert Intent(intent="x", confidence=0.0).confidence == 0.0
    assert Intent(intent="x", confidence=1.0).confidence == 1.0


def test_entity_type_value_metadata() -> None:
    e = Entity(type="person", name="علی", value="Ali", raw_text="علی", metadata={"formal": True})
    assert e.type is EntityType.PERSON
    assert e.name == "علی" and e.value == "Ali" and e.metadata["formal"] is True
    assert Entity(type="location", name="تهران").type is EntityType.LOCATION


def test_entity_requires_some_content() -> None:
    with pytest.raises(ValidationError):
        Entity(type="person")
    with pytest.raises(ValidationError):
        Entity(type="person", name=" ", raw_text=" ")  # blanks stripped -> empty


def test_entity_unknown_type_rejected() -> None:
    with pytest.raises(ValidationError):
        Entity(type="alien", name="x")  # type: ignore[arg-type]


def test_datetime_resolved_requires_tz_aware_iso8601() -> None:
    ok = DateTimeInfo(original_expression="فردا ساعت ۸ شب", resolved_iso8601="2026-11-30T20:00:00+03:30",
                      is_resolved=True, timezone="Asia/Tehran")
    assert ok.is_resolved and ok.original_expression == "فردا ساعت ۸ شب"
    with pytest.raises(ValidationError):  # naive (no tz)
        DateTimeInfo(resolved_iso8601="2026-11-30T20:00:00", is_resolved=True)
    with pytest.raises(ValidationError):  # not ISO
        DateTimeInfo(resolved_iso8601="tomorrow", is_resolved=True)
    with pytest.raises(ValidationError):  # resolved flag inconsistent
        DateTimeInfo(resolved_iso8601="2026-11-30T20:00:00Z", is_resolved=False)


def test_datetime_original_preserved_and_unknown() -> None:
    d = DateTimeInfo(original_expression="Friday at 8", is_resolved=False, ambiguous=True, missing=["am_pm"])
    assert d.resolved_iso8601 is None and d.ambiguous and d.missing == ["am_pm"]
    assert DateTimeInfo(original_expression=None).original_expression is None


def test_intent_extraction_result_shape() -> None:
    r = IntentExtractionResult(
        original_input="فردا یادم بنداز", language=Language.PERSIAN,
        intents=[Intent(intent="create_reminder", task="x"), Intent(intent="tell_joke")],
        status=ProcessingStatus.NEEDS_CLARIFICATION, warnings=["w"], provider="mock",
    )
    assert len(r.intents) == 2  # multiple intents preserved
    assert r.intents[0].intent == "create_reminder" and r.intents[1].intent == "tell_joke"
    assert r.language is Language.PERSIAN and r.schema_version == "1.0"
    assert r.model_dump(mode="json")["language"] == "fa"


def test_provider_extraction_minimal() -> None:
    p = ProviderExtraction.model_validate({"intents": [{"intent": "tell_joke", "confidence": 0.8}]})
    assert p.intents[0].intent == "tell_joke"
    assert ProviderExtraction.model_validate({}).intents == []


def test_extra_fields_ignored_and_persian_preserved() -> None:
    r = IntentExtractionResult.model_validate({
        "original_input": "سلام", "language": "fa", "intents": [], "status": "ok",
        "warnings": [], "provider": "mock", "unknown": 1,
    })
    assert r.original_input == "سلام"


def test_structured_output_alias() -> None:
    assert StructuredOutput is IntentExtractionResult


def test_invalid_status_and_language_rejected() -> None:
    with pytest.raises(ValidationError):
        IntentExtractionResult(original_input="x", language="klingon", status="ok")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntentExtractionResult(original_input="x", status="done")  # type: ignore[arg-type]


def test_json_schema_available_for_prompt() -> None:
    s = ProviderExtraction.model_json_schema()
    assert s["type"] == "object"
    intent_props = s["$defs"]["Intent"]["properties"]
    for field in ("intent", "task", "entities", "datetime", "parameters", "confidence",
                  "requires_clarification", "clarification_question"):
        assert field in intent_props, field
