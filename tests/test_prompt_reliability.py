"""Offline regression tests for general prompt hardening; no network or historical-case hardcoding."""

from __future__ import annotations

from llm_structured_engine.prompts import SYSTEM_PROMPT_TEMPLATE, build_messages, system_prompt
from llm_structured_engine.schemas import KNOWN_INTENTS, DateTimePrecision, ProviderExtraction

REF = "2026-11-30T10:00:00+00:00"


def test_create_task_separate_from_create_reminder_and_shopping() -> None:
    assert "create_task" in KNOWN_INTENTS
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    assert "`create_task`" in p
    assert "shopping/purchasing" in p
    assert "do not classify a shopping request as\n  `create_reminder`" in p
    assert "explicit request to be reminded" in p
    assert "`today` alone does not make a shopping request a reminder" in p
    assert "tell_joke" in p and "general_conversation" in p


def test_no_actionable_and_no_fabricated_statements() -> None:
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    assert "If no actionable intent exists,\n  return an empty `intents` list" in p
    assert "Do not use `general_conversation` merely to" in p
    assert "ordinary statement, observation, fact, or small talk" in p
    assert "NEVER fabricate a task" in p
    assert "NEVER invent people,\n  dates, actions, or entities" in p
    assert "NEVER invent or guess a missing date/time" in p


def test_persian_and_english_correction_negation_final_reading() -> None:
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    for phrase in ("نه", "منظورم", "بله", "نه به فلان", "به فلان"):
        assert phrase in p
    for phrase in ("`not`, `no`, `actually`, `I mean`, `I meant`, `not X`"):
        assert phrase in p
    assert "Output only the FINAL corrected reading" in p
    assert "do not retain a\n  superseded person/entity" in p
    assert "do not create duplicate conflicting\n  intents" in p
    assert "not treat a mention in the original message as a fabricated\n  final entity" in p
    assert "`original_input` is preserved separately by the engine" in p


def test_multiple_reminders_and_shared_date_context() -> None:
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    assert "MULTIPLE REMINDERS" in p
    assert "preserve every independent reminder separately" in p
    assert "shared day applies to several reminders" in p
    assert "`tomorrow at 7 AM` + `tomorrow at 10 AM`" in p
    assert "do\n  not leave `at 10 AM` unresolved merely because the shared day is in another" in p
    assert "inherited context must not invent a missing date" in p


def test_datetime_precision_and_consistency_contract() -> None:
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    allowed = [v.value for v in DateTimePrecision]
    for value in allowed:
        assert f"`{value}`" in p
    assert "`unknown`, `date`,\n  `daypart`, `hour`, `minute`, `second`" in p
    assert "not `day`" in p
    assert "timezone-aware ISO-8601" in p
    assert "`resolved_iso8601`\n  must be timezone-aware and null unless `is_resolved=true`" in p
    assert "Never set\n  `is_resolved=true` without `resolved_iso8601`" in p
    assert "original_expression" in p


def test_concise_output_and_no_original_input_in_provider_output() -> None:
    p = system_prompt(reference_datetime=REF, timezone="UTC")
    assert "no markdown/prose" in p
    assert "no repeated\n  keys" in p
    assert "no duplicate intents" in p
    assert "no `original_input` field inside provider output" in " ".join(p.split())
    assert "Only one JSON object" in p or "return only the JSON object" in p


def test_build_messages_is_pure_and_reference_aware() -> None:
    a = build_messages("  hello  ", reference_datetime=REF, timezone="UTC")
    b = build_messages("hello", reference_datetime=REF, timezone="UTC")
    assert a == b
    assert a[1]["content"].endswith("MESSAGE:\nhello")
    assert "Reference datetime (explicit): 2026-11-30T10:00:00+00:00" in a[0]["content"]
    assert "Timezone (explicit): UTC" in a[0]["content"]
    assert "not provided; do not resolve relative dates" not in a[0]["content"]
    assert SYSTEM_PROMPT_TEMPLATE.startswith("You are a precise")
    ProviderExtraction.model_json_schema()  # schema remains valid
