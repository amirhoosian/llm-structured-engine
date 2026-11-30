"""End-to-end engine tests with a MOCKED provider (no network, no API key)."""

from __future__ import annotations

import json

import pytest

from llm_structured_engine.engine import EngineError, extract_intents
from llm_structured_engine.mock_provider import MockProvider
from llm_structured_engine.parser import ParseError
from llm_structured_engine.provider import ProviderError
from llm_structured_engine.schemas import Language, ProcessingStatus

REF = "2026-11-29T10:00:00+03:30"
TZ = "Asia/Tehran"


def _provider(payload: dict | str) -> MockProvider:
    return MockProvider(default_response=payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False))


def _reminder_reply(expr: str, task: str = "تماس با علی", intent: str = "create_reminder", lang: str = "fa") -> dict:
    return {"language": lang, "intents": [{
        "intent": intent, "task": task,
        "entities": [{"name": "علی", "type": "person"}],
        "datetime": {"original_expression": expr},
        "confidence": 0.95, "requires_clarification": False,
    }]}


# --- Example A: Persian reminder, resolved --------------------------------

def test_persian_reminder_resolved_no_clarification() -> None:
    provider = _provider(_reminder_reply("فردا ساعت ۸ شب", task="تماس با علی"))
    r = extract_intents("فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم", provider, reference_datetime=REF, timezone=TZ)
    assert r.language is Language.PERSIAN
    assert len(r.intents) == 1
    i = r.intents[0]
    assert i.intent == "create_reminder" and i.task == "تماس با علی"
    assert i.entities[0].name == "علی" and i.entities[0].type.value == "person"
    assert i.datetime and i.datetime.is_resolved and i.datetime.resolved_iso8601 == "2026-11-30T20:00:00+03:30"
    assert i.datetime.original_expression == "فردا ساعت ۸ شب"
    assert i.requires_clarification is False and i.clarification_question is None
    assert r.original_input == "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم"
    assert r.provider == "mock"


# --- Example E: English reminder, equivalent ------------------------------

def test_english_reminder_equivalent() -> None:
    provider = _provider({"language": "en", "intents": [{
        "intent": "create_reminder", "task": "Call Ali",
        "entities": [{"name": "Ali", "type": "person"}],
        "datetime": {"original_expression": "tomorrow at 8 PM"}, "confidence": 0.95}]})
    r = extract_intents("Remind me tomorrow at 8 PM to call Ali.", provider, reference_datetime="2026-11-29T10:00:00+00:00", timezone="UTC")
    i = r.intents[0]
    assert r.language is Language.ENGLISH and i.intent == "create_reminder" and i.task == "Call Ali"
    assert i.datetime and i.datetime.resolved_iso8601 == "2026-11-30T20:00:00+00:00"
    assert i.requires_clarification is False


# --- Example B: missing time ----------------------------------------------

def test_missing_time_requires_clarification_no_invented_time() -> None:
    provider = _provider(_reminder_reply("فردا", task="تماس با علی"))
    r = extract_intents("فردا یادم بنداز با علی تماس بگیرم", provider, reference_datetime=REF, timezone=TZ)
    i = r.intents[0]
    assert i.intent == "create_reminder" and i.task == "تماس با علی"
    assert i.entities[0].name == "علی"
    assert i.requires_clarification is True
    assert "time" in i.missing_fields
    assert i.datetime is not None and not i.datetime.is_resolved and i.datetime.resolved_iso8601 is None
    assert i.clarification_question  # concise question generated
    assert r.status is ProcessingStatus.NEEDS_CLARIFICATION


# --- Example F: ambiguity / missing task ----------------------------------

def test_missing_task_reminder_clarifies_not_fabricated() -> None:
    # "جمعه ساعت ۸ یادم بنداز" -> reminder; task missing; Friday at 8 ambiguous AM/PM
    provider = _provider({"language": "fa", "intents": [{
        "intent": "create_reminder", "task": "",
        "datetime": {"original_expression": "جمعه ساعت ۸"}, "confidence": 0.7}]})
    r = extract_intents("جمعه ساعت ۸ یادم بنداز", provider, reference_datetime=REF, timezone=TZ)
    i = r.intents[0]
    assert i.intent == "create_reminder" and i.task == ""  # task NOT fabricated
    assert i.requires_clarification is True and "task" in i.missing_fields
    assert i.clarification_question  # asks what to remind about
    assert i.datetime is not None and not i.datetime.is_resolved  # AM/PM not guessed


def test_ambiguous_friday_at_8_no_ampm_not_guessed() -> None:
    provider = _provider({"language": "en", "intents": [{
        "intent": "create_reminder", "task": "x",
        "datetime": {"original_expression": "Friday at 8"}, "confidence": 0.8}]})
    r = extract_intents("remind me Friday at 8 to x", provider, reference_datetime="2026-11-29T10:00:00+00:00", timezone="UTC")
    i = r.intents[0]
    assert i.datetime is not None and not i.datetime.is_resolved and "am_pm" in i.datetime.missing
    assert i.requires_clarification is True


# --- Example C: multiple intents ------------------------------------------

def test_multiple_intents_preserved_independently_persian() -> None:
    provider = _provider({"language": "fa", "intents": [
        {"intent": "tell_joke", "task": "گفتن یک جوک", "confidence": 0.9},
        {"intent": "create_reminder", "task": "تماس با علی",
         "entities": [{"name": "علی", "type": "person"}],
         "datetime": {"original_expression": "فردا ساعت ۹ شب"}, "confidence": 0.9},
    ]})
    r = extract_intents("یه جوک بگو و فردا ساعت ۹ شب یادم بنداز به علی زنگ بزنم", provider, reference_datetime=REF, timezone=TZ)
    assert [i.intent for i in r.intents] == ["tell_joke", "create_reminder"]
    assert len(r.intents) == 2
    joke = next(i for i in r.intents if i.intent == "tell_joke")
    rem = next(i for i in r.intents if i.intent == "create_reminder")
    assert joke.task == "گفتن یک جوک" and joke.datetime is None and not joke.requires_clarification
    assert rem.task == "تماس با علی" and rem.datetime and rem.datetime.resolved_iso8601 == "2026-11-30T21:00:00+03:30"


# --- Example D: general conversation --------------------------------------

def test_tell_joke_not_reminder() -> None:
    provider = _provider({"language": "fa", "intents": [{"intent": "tell_joke", "task": "گفتن یک جوک", "confidence": 0.95}]})
    r = extract_intents("یه جوک خنده‌دار بگو", provider)
    assert len(r.intents) == 1 and r.intents[0].intent == "tell_joke"
    assert not r.intents[0].requires_clarification
    assert r.status is not ProcessingStatus.NEEDS_CLARIFICATION


def test_general_conversation() -> None:
    provider = _provider({"language": "en", "intents": [{"intent": "general_conversation", "task": "small talk", "confidence": 0.8}]})
    r = extract_intents("hello there", provider)
    assert r.intents[0].intent == "general_conversation"


# --- language detection ----------------------------------------------------

def test_language_detected_when_provider_silent() -> None:
    provider = _provider({"intents": [{"intent": "tell_joke", "confidence": 0.9}]})  # no language
    fa = extract_intents("یه جوک بگو", provider)
    en = extract_intents("tell me a joke", provider)
    assert fa.language is Language.PERSIAN and en.language is Language.ENGLISH


def test_original_input_preserved_exactly() -> None:
    raw = "  فردا   ساعت ۸ شب  یادم بنداز  "
    provider = _provider(_reminder_reply("فردا ساعت ۸ شب"))
    r = extract_intents(raw, provider, reference_datetime=REF, timezone=TZ)
    assert r.original_input == raw  # unmodified


# --- no fabrication --------------------------------------------------------

def test_provider_resolved_datetime_not_trusted() -> None:
    # provider claims resolved; engine recomputes from original_expression only
    provider = _provider({"language": "en", "intents": [{
        "intent": "create_reminder", "task": "x",
        "datetime": {"original_expression": "tomorrow at 8 PM",
                     "resolved_iso8601": "1999-01-01T00:00:00+00:00", "is_resolved": True},
        "confidence": 0.9}]})
    r = extract_intents("remind me tomorrow at 8 PM to x", provider, reference_datetime="2026-11-29T10:00:00+00:00", timezone="UTC")
    dt = r.intents[0].datetime
    assert dt and dt.resolved_iso8601 == "2026-11-30T20:00:00+00:00"  # not 1999


# --- context + warnings ----------------------------------------------------

def test_unknown_timezone_warning_and_unresolved() -> None:
    provider = _provider(_reminder_reply("فردا ساعت ۸ شب"))
    r = extract_intents("x", provider, reference_datetime=REF, timezone="Not/AZone")
    assert any("timezone" in w.lower() or "Not/AZone" in w for w in r.warnings)
    assert r.intents[0].datetime is not None and not r.intents[0].datetime.is_resolved
    assert r.timezone is None


def test_no_reference_warning() -> None:
    provider = _provider({"intents": [{"intent": "tell_joke", "confidence": 0.9}]})
    r = extract_intents("یه جوک بگو", provider)
    assert any("reference" in w.lower() for w in r.warnings)


def test_mock_provider_labeled_not_real_llm() -> None:
    provider = _provider({"intents": []})
    r = extract_intents("x", provider)
    assert r.provider == "mock"
    assert any("not" in w.lower() and "real llm" in w.lower() for w in r.warnings)
    assert r.status is ProcessingStatus.NO_INTENT


def test_provider_clarification_preserved() -> None:
    provider = _provider({"intents": [{"intent": "create_reminder", "task": "x",
        "requires_clarification": True, "clarification_question": "چه زمانی؟"}]})
    r = extract_intents("یادم بنداز", provider, reference_datetime=REF, timezone=TZ)
    assert r.intents[0].requires_clarification and r.intents[0].clarification_question == "چه زمانی؟"


# --- errors ----------------------------------------------------------------

@pytest.mark.parametrize("bad", ["", "   ", "\n\t", "\x00"])
def test_empty_input_rejected(bad: str) -> None:
    with pytest.raises(EngineError):
        extract_intents(bad, _provider({"intents": []}))


def test_non_string_input_rejected() -> None:
    with pytest.raises(EngineError):
        extract_intents(None, _provider({"intents": []}))  # type: ignore[arg-type]


def test_provider_error_wrapped() -> None:
    class Boom(MockProvider):
        def complete(self, messages):  # type: ignore[no-untyped-def]
            raise ProviderError("down")
    with pytest.raises(EngineError):
        extract_intents("x", Boom())


def test_invalid_provider_output_rejected() -> None:
    with pytest.raises(ParseError):
        extract_intents("x", _provider("not json"))
    with pytest.raises(ParseError):
        extract_intents("x", _provider(json.dumps(["array"])))  # arrays rejected
    with pytest.raises(ParseError):
        extract_intents("x", _provider(json.dumps({"intents": [{"intent": "x", "confidence": 5}]})))
