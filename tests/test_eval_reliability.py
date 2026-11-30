"""Offline regression tests for evaluation instrumentation and provider robustness.

No network is used. Kilo HTTP behavior is exercised only with httpx.MockTransport.
No production prompt, intent, schema, scoring, or provider semantics are changed.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from evals.dataset import EvalCase
from evals.metrics import MetricBook
from evals.scoring import _Counting, _scrub_secrets, eval_engine
from llm_structured_engine.kilo_provider import KiloProvider
from llm_structured_engine.mock_provider import MockProvider
from llm_structured_engine.provider import ProviderError

CTX = {"reference_datetime": "2026-11-30T10:00:00+00:00", "timezone": "UTC"}
P4_INPUT = "به سارا زنگ بزن، نه به مریم؛ منظورم مریم بود"
P5_INPUT = "امروز هوا خیلی خوبه و آسمون آبیه"
E5_INPUT = "The sky is blue and the weather is beautiful today."
E3_INPUT = "Wake me up tomorrow at 7 AM and remind me to email Alex at 10 AM."
KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KEY = "test-key-do-not-log-123"


def _case(**kw) -> EvalCase:
    base = {
        "id": "c",
        "kind": "engine",
        "category": "single_intent",
        "input": "x",
        "context": CTX,
        "expected": {},
    }
    base.update(kw)
    return EvalCase(**base)


def _reply(intents: list, language: str = "fa") -> str:
    return json.dumps({"language": language, "intents": intents}, ensure_ascii=False)


def _provider(raw: str) -> _Counting:
    return _Counting(MockProvider(default_response=raw))


# ----------------------------- Saved-case raw outputs -----------------------------

P1_RAW = _reply([
    {
        "intent": "create_reminder",
        "task": "زنگ زدن به سارا فردا ساعت ۹ صبح",
        "entities": [
            {"type": "person", "name": "سارا", "raw_text": "سارا"},
            {"type": "datetime", "name": "فردا ساعت ۹ صبح", "value": "2026-12-01T09:00:00+00:00", "raw_text": "فردا ساعت ۹ صبح"},
        ],
        "datetime": {
            "original_expression": "فردا ساعت ۹ صبح",
            "resolved_iso8601": "2026-12-01T09:00:00+00:00",
            "is_resolved": True,
            "timezone": "UTC",
            "reference_datetime": "2026-11-30T10:00:00+00:00",
            "missing": [],
            "precision": "hour",
        },
        "parameters": {"action": "call", "recipient": "سارا"},
        "confidence": 0.95,
    }
], language="fa")

E1_RAW = _reply([
    {
        "intent": "create_reminder",
        "task": "Remind me tomorrow at 9 AM to call Sara",
        "entities": [{"type": "person", "name": "Sara", "value": "Sara", "raw_text": "Sara"}],
        "datetime": {
            "original_expression": "tomorrow at 9 AM",
            "resolved_iso8601": "2026-12-01T09:00:00+00:00",
            "is_resolved": True,
            "timezone": "UTC",
            "reference_datetime": "2026-11-30T10:00:00+00:00",
            "precision": "hour",
        },
        "confidence": 0.95,
    }
], language="en")

E4_RAW = json.dumps({
    "language": "en",
    "intents": [{
        "intent": "create_reminder",
        "task": "Remind me to call Maryam",
        "entities": [{"type": "person", "name": "Maryam", "value": "Maryam", "raw_text": "Maryam"}],
        "datetime": None,
        "parameters": {"action": "call", "contact": "Maryam"},
        "confidence": 0.9,
        "requires_clarification": True,
        "missing_fields": ["datetime"],
        "warnings": ["User corrected 'Sara' to 'Maryam'; no reminder time specified"],
    }],
}, ensure_ascii=False)

E2_RAW = json.dumps({
    "language": "en",
    "intents": [{
        "intent": "create_shopping_list",
        "task": "buy milk and bread from the store today",
        "entities": [
            {"type": "other", "name": "milk", "value": None, "raw_text": "milk"},
            {"type": "other", "name": "bread", "value": None, "raw_text": "bread"},
            {"type": "location", "name": "store", "value": None, "raw_text": "the store"},
            {"type": "date", "name": "today", "value": None, "raw_text": "today"},
        ],
        "datetime": {
            "original_expression": "today",
            "resolved_iso8601": "2026-11-30T00:00:00+00:00",
            "is_resolved": True,
            "timezone": "UTC",
            "reference_datetime": "2026-11-30T10:00:00+00:00",
            "missing": [],
            "precision": "day",  # invalid DateTimePrecision; valid JSON
        },
        "parameters": {"items": ["milk", "bread"], "location": "store"},
        "confidence": 0.9,
    }],
}, ensure_ascii=False)

P4_RAW = json.dumps({
    "language": "fa",
    "intents": [{
        "intent": "general_conversation",
        "task": "",
        "entities": [
            {"type": "person", "name": "سارا", "raw_text": "سارا"},
            {"type": "person", "name": "مریم", "raw_text": "مریم"},
        ],
        "datetime": None,
        "parameters": {},
        "confidence": 0.6,
        "requires_clarification": True,
        "missing_fields": ["action"],
        "warnings": ["پیام حاوی تصحیح نام شخص است و اقدام نهایی مشخص نیست"],
    }],
}, ensure_ascii=False)

P5_RAW = json.dumps({
    "language": "fa",
    "intents": [{
        "intent": "general_conversation",
        "task": "",
        "entities": [
            {"type": "datetime", "name": "today", "value": "2026-11-30", "raw_text": "امروز"},
            {"type": "other", "name": "weather", "value": None, "raw_text": "هوا"},
            {"type": "other", "name": "sky", "value": None, "raw_text": "آسمون"},
        ],
        "datetime": {"original_expression": "امروز", "resolved_iso8601": "2026-11-30T00:00:00+00:00", "is_resolved": True, "timezone": "UTC", "precision": "date"},
        "confidence": 0.9,
    }],
}, ensure_ascii=False)

E5_RAW = json.dumps({"language": "en", "intents": [{"intent": "general_conversation", "task": "", "entities": [], "datetime": None, "confidence": 0.95}]}, ensure_ascii=False)

E3_RAW = json.dumps({
    "language": "en",
    "intents": [
        {
            "intent": "create_reminder",
            "task": "Wake me up tomorrow at 7 AM",
            "entities": [{"type": "person", "name": None, "raw_text": "me"}],
            "datetime": {"original_expression": "tomorrow at 7 AM", "resolved_iso8601": "2026-12-01T07:00:00+00:00", "is_resolved": True, "timezone": "UTC", "precision": "hour"},
            "parameters": {"action": "wake_up"},
            "confidence": 0.95,
        },
        {
            "intent": "create_reminder",
            "task": "remind me to email Alex at 10 AM",
            "entities": [{"type": "person", "name": None, "raw_text": "me"}, {"type": "person", "name": "Alex", "value": "Alex", "raw_text": "Alex"}],
            "datetime": {"original_expression": "at 10 AM", "resolved_iso8601": None, "is_resolved": False, "ambiguous": True, "ambiguity_reason": "missing date", "missing": ["date"], "precision": "hour"},
            "parameters": {"action": "remind", "topic": "email Alex", "recipient": "me"},
            "confidence": 0.8,
            "requires_clarification": True,
            "missing_fields": ["datetime"],
            "warnings": ["Reminder time '10 AM' lacks a date and cannot be resolved without assumption."],
        },
    ],
}, ensure_ascii=False)

EMPTY_NO_INTENT_RAW = json.dumps({"language": "en", "intents": []}, ensure_ascii=False)


# ----------------------------- Phase 1: state isolation -----------------------------

class FlakyOnce(MockProvider):
    """First call succeeds; second call raises ProviderError once. No retry."""

    def __init__(self, raw: str) -> None:
        super().__init__(default_response=raw)
        self.complete_calls = 0

    def complete(self, messages, *, json_mode: bool | None = None):  # type: ignore[no-untyped-def]
        self.complete_calls += 1
        if self.complete_calls == 1:
            return self._default
        raise ProviderError("transport boom")


def test_p3_transport_failure_after_previous_success_clears_all_state() -> None:
    inner = FlakyOnce(P1_RAW)
    provider = _Counting(inner)
    dims: dict = {}
    book = MetricBook()

    first = eval_engine(
        _case(
            id="P1",
            input="فردا ساعت ۹ صبح به سارا زنگ بزن",
            expected={"intent_ids": ["create_reminder"], "n_intents": 1},
        ),
        dims, book, provider=provider,
    )
    assert first.schema_valid is True
    assert first.raw_provider is not None
    assert provider.last_raw is not None
    calls_before = provider.calls
    attempted_before = provider.attempted_requests
    successful_before = provider.successful_responses
    failed_before = provider.failed_responses

    second = eval_engine(
        _case(
            id="P3",
            input="فردا ساعت ۸ بیدارم کن و ساعت ۹ جلسه با علی رو یادآوری کن",
            expected={"n_intents": 2},
        ),
        dims, book, provider=provider,
    )

    # Exactly one attempted request for the failed case; no retry; no previous-case state.
    assert provider.calls - calls_before == 1
    assert provider.attempted_requests - attempted_before == 1
    assert provider.successful_responses == successful_before
    assert provider.failed_responses - failed_before == 1
    assert provider.provider_complete_successes == 1
    assert provider.provider_api_failures == 1
    assert inner.complete_calls == 2
    assert provider.no_retry is True
    assert provider.last_raw is None
    assert provider.last_usage is None
    assert provider.last_transport_latency_ms is None
    assert provider.last_http_status is None
    assert provider.last_http_response_received is False
    assert provider.last_complete_latency_ms is not None
    assert provider.last_provider_error_type == "ProviderError"
    assert provider.last_error == "transport boom"

    assert second.passed is False
    assert second.failures == ["provider_failure"]
    assert second.actual is None
    assert second.raw_provider is None
    assert second.schema_valid is False
    assert second.json_parsing_ok is False
    assert second.json_schema_ok is False
    assert second.original_input_preserved is False
    assert second.provider_api_ok is False
    assert second.provider_failure is True
    assert second.invalid_output is False
    assert second.fabricated_content is False
    assert second.metric_results["schema_validity"] is False
    assert second.metric_results["json_schema_ok"] is False
    assert second.metric_results["json_parsing_ok"] is False
    assert second.metric_results["schema_valid"] is False
    assert second.metric_results["original_preserved"] is False
    assert second.metric_results["original_input_preserved"] is False
    assert second.metric_results["actual_present"] is False
    assert second.metric_results["provider_api_ok"] is False


def test_no_output_sentinels_do_not_inherit_previous_case() -> None:
    provider = _Counting(FlakyOnce(P1_RAW))
    dims: dict = {}
    eval_engine(_case(expected={"n_intents": 1}), dims, MetricBook(), provider=provider)
    assert provider.last_raw is not None
    invalid = _provider("not json")
    res = eval_engine(_case(expected={"n_intents": 1}), dims, MetricBook(), provider=invalid)
    assert res.raw_provider == "not json"  # current invalid output, not previous successful raw
    assert res.schema_valid is False
    assert res.actual is None
    assert res.original_input_preserved is False


# ----------------------------- Phase 2: saved-case regressions -----------------------------

def test_e2_valid_json_but_invalid_pydantic_datetime_precision() -> None:
    raw = E2_RAW
    json.loads(raw)  # JSON parsing succeeds; schema validation does not
    provider = _provider(raw)
    res = eval_engine(
        _case(
            id="E2",
            input="I need to buy milk and bread from the store today.",
            expected={"intent_ids": ["create_task"], "n_intents": 1, "no_fabricated_task": True, "no_fabricated_datetime": True},
        ),
        {}, MetricBook(), provider=provider,
    )

    assert res.invalid_output is True
    assert res.provider_failure is False
    assert res.provider_api_ok is True
    assert res.actual is None
    assert res.schema_valid is False
    assert res.json_parsing_ok is True       # JSON parsing OK
    assert res.json_schema_ok is False      # Pydantic schema invalid
    assert res.metric_results["json_parsing_ok"] is True
    assert res.metric_results["json_schema_ok"] is False
    assert res.metric_results["schema_validity"] is False
    assert res.metric_results["validation_error_category"] == "invalid_schema"
    assert res.metric_results["validation_error_type"] == "ValidationError"
    assert "precision" in res.metric_results["validation_error"]
    assert provider.calls == 1 and provider.successful_responses == 1 and provider.failed_responses == 0
    assert res.failures == ["invalid_output"]
    assert res.metric_results["validation_error_category"] == "invalid_schema"
    assert res.metric_results["validation_error_category"] != "invalid_json"


def test_e2_invalid_json_is_distinct_from_schema_validation() -> None:
    provider = _provider("not json")
    res = eval_engine(_case(expected={}), {}, MetricBook(), provider=provider)
    assert res.invalid_output is True
    assert res.json_parsing_ok is False
    assert res.json_schema_ok is False
    assert res.metric_results["validation_error_category"] == "invalid_json"
    assert res.metric_results["validation_error_type"] == "JSONDecodeError"
    assert res.original_input_preserved is False


def test_p4_correction_separate_from_fabrication_and_original_input() -> None:
    provider = _provider(P4_RAW)
    book = MetricBook()
    res = eval_engine(
        _case(
            id="P4",
            category="negation_correction",
            input=P4_INPUT,
            expected={
                "intent_ids": ["create_reminder"],
                "n_intents": 1,
                "entity_names": ["مریم"],
                "original_preserved": True,
                "no_fabricated_task": True,
                "no_fabricated_datetime": True,
                "negation_correction": True,
                "superseded_entity": "سارا",
                "corrected_entity": "مریم",
                "no_duplicate_conflicting_reminders": True,
            },
        ),
        {}, book, provider=provider,
    )

    assert res.schema_valid is True
    assert res.original_input_preserved is True
    assert res.actual["original_input"] == P4_INPUT  # original retains سارا/منظورم provenance
    assert res.original_input_preserved is True
    names = {e["name"] for e in res.actual["intents"][0]["entities"]}
    assert names == {"سارا", "مریم"}  # actual production output retains source name

    # Separate correction/negation metric...
    assert res.correction_success is False
    assert res.no_superseded_entity is False
    assert res.metric_results["no_superseded_entity"] is False
    assert res.metric_results["correction_success"] is False
    assert res.metric_results["no_duplicate_conflicting_reminders"] is False
    assert res.metric_results["no_sara_final"] is False
    assert "negation_correction_failure" in res.failures
    assert book.report()["correction_accuracy"] == 0.0
    assert book.report()["counts"]["correction_total"] == 1

    # ...separate from fabricated content. A verbatim superseded source name is not invented.
    assert res.fabricated_content is False
    assert res.invented["violation"] is False
    assert res.invented["invented_content"] is False
    assert res.metric_results["fabricated_content"] is False
    assert "fabricated_content" not in res.failures
    # noSara is not smuggled into fabrication
    assert res.no_superseded_entity is False
    assert res.original_input_preserved is True


def test_p5_e5_no_intent_empty_intents_scored_distinctly_from_general_conversation() -> None:
    # P5/E5 saved model outputs remain production-invalid semantically, but schema-valid.
    p5 = eval_engine(
        _case(id="P5", input=P5_INPUT, expected={"n_intents": 0, "intent_ids": [], "no_fabricated_task": True, "no_fabricated_datetime": True, "no_intent": True}),
        {}, MetricBook(), provider=_provider(P5_RAW),
    )
    e5 = eval_engine(
        _case(id="E5", input=E5_INPUT, expected={"n_intents": 0, "intent_ids": [], "no_fabricated_task": True, "no_fabricated_datetime": True, "no_intent": True}, ),
        {}, MetricBook(), provider=_provider(E5_RAW),
    )
    # E5 uses English raw; correct language handling isn't required here
    assert p5.schema_valid is True
    assert p5.actual["intents"] and p5.actual["intents"][0]["intent"] == "general_conversation"
    assert p5.correct_no_intent is False
    assert p5.metric_results["no_intent"]["empty_intents"] is False
    assert p5.metric_results["no_intent"]["no_intent_status"] is False
    assert p5.metric_results["no_intent"]["general_conversation"] is True
    assert "intent_mismatch" in p5.failures

    assert e5.actual["intents"] and e5.actual["intents"][0]["intent"] == "general_conversation"
    assert e5.correct_no_intent is False
    assert e5.metric_results["no_intent"]["empty_intents"] is False
    assert "intent_mismatch" in e5.failures

    # Empty intents + no_intent is distinct from general_conversation.
    good = eval_engine(
        _case(id="empty", input=E5_INPUT, expected={"n_intents": 0, "intent_ids": [], "no_fabricated_task": True, "no_fabricated_datetime": True, "no_intent": True}),
        {}, MetricBook(), provider=_provider(EMPTY_NO_INTENT_RAW),
    )
    assert good.passed is True
    assert good.correct_no_intent is True
    assert good.actual["intents"] == []
    assert good.actual["status"] == "no_intent"
    assert good.metric_results["no_intent"]["empty_intents"] is True
    assert good.metric_results["no_intent"]["no_intent_status"] is True
    assert good.metric_results["no_intent"]["general_conversation"] is False
    assert good.fabricated_content is False
    assert good.original_input_preserved is True


def test_e3_multi_intent_separate_from_datetime_completeness_and_honest_clarification() -> None:
    res = eval_engine(
        _case(
            id="E3",
            input=E3_INPUT,
            expected={
                "intent_ids": ["create_reminder"],
                "n_intents": 2,
                "entity_names": ["Alex"],
                "datetime_iso": "2026-12-01T10:00:00+00:00",
            },
        ),
        {}, MetricBook(), provider=_provider(E3_RAW),
    )

    assert res.schema_valid is True
    n = len(res.actual["intents"])
    assert n == 2
    n_reminders = sum(1 for i in res.actual["intents"] if i["intent"] == "create_reminder")
    assert n_reminders == 2
    assert res.metric_results["multi_intent"]["predicted_count"] == 2
    assert res.metric_results["multi_intent"]["expected_count"] == 2
    assert res.metric_results["multi_intent"]["passed"] is True
    assert res.metric_results["multi_intent_recognized_separate_from_datetime"]["n_intents"] == 2
    assert "multi_intent_loss" not in res.failures

    # Datetime incompleteness is separate; no fabrication is not invented resolved time.
    assert res.metric_results["datetime"]["wrong"] is True
    assert "datetime_wrong" in res.failures
    assert res.metric_results["datetime"]["separate_from_multi_intent"] is True
    second = res.actual["intents"][1]
    assert second["datetime"]["original_expression"] == "at 10 AM"
    assert second["datetime"]["resolved_iso8601"] is None
    assert second["datetime"]["is_resolved"] is False
    assert second["requires_clarification"] is True
    assert "date" in second["datetime"]["missing"]
    assert second["clarification_question"]
    assert res.actual["status"] == "needs_clarification"
    assert res.fabricated_content is False


# ----------------------------- Existing passing cases remain passing -----------------------------

def test_p1_unchanged_expectations_still_pass() -> None:
    res = eval_engine(
        _case(
            id="P1",
            input="فردا ساعت ۹ صبح به سارا زنگ بزن",
            expected={"intent_ids": ["create_reminder"], "n_intents": 1, "entity_names": ["سارا"], "datetime_iso": "2026-12-01T09:00:00+00:00", "original_preserved": True},
        ),
        {}, MetricBook(), provider=_provider(P1_RAW),
    )
    assert res.passed is True
    assert res.schema_valid is True and res.original_input_preserved is True and res.fabricated_content is False
    assert res.actual["status"] == "ok"


def test_e1_unchanged_expectations_still_pass() -> None:
    res = eval_engine(
        _case(
            id="E1",
            input="Remind me tomorrow at 9 AM to call Sara.",
            expected={"intent_ids": ["create_reminder"], "n_intents": 1, "entity_names": ["Sara"], "datetime_iso": "2026-12-01T09:00:00+00:00", "original_preserved": True},
        ),
        {}, MetricBook(), provider=_provider(E1_RAW),
    )
    assert res.passed is True
    assert res.schema_valid is True and res.original_input_preserved is True and res.fabricated_content is False
    assert res.actual["status"] == "ok"


def test_e4_unchanged_expectations_still_pass() -> None:
    res = eval_engine(
        _case(
            id="E4",
            category="negation_correction",
            input="Remind me to call Sara — actually, I mean Maryam, not Sara.",
            expected={"intent_ids": ["create_reminder"], "n_intents": 1, "entity_names": ["Maryam"], "original_preserved": True},
        ),
        {}, MetricBook(), provider=_provider(E4_RAW),
    )
    assert res.passed is True
    assert res.schema_valid is True and res.original_input_preserved is True
    assert res.actual["intents"][0]["intent"] == "create_reminder"
    names = {e["name"] for e in res.actual["intents"][0]["entities"]}
    assert names == {"Maryam"}
    assert res.actual["original_input"].find("Sara") != -1  # original provenance retained
    assert not any("Sara" == (e.get("name") or "") for e in res.actual["intents"][0]["entities"])
    assert res.fabricated_content is False
    assert res.actual["status"] == "needs_clarification"  # honest missing time; not a fabricated result


# ----------------------------- Phase 3: provider + parser robustness -----------------------------

def _kilo_with_transport(handler: Callable[[httpx.Request], httpx.Response], *, base_url: str = KILO_BASE) -> tuple[KiloProvider, httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(wrapped))
    provider = KiloProvider(api_key=KEY, base_url=base_url, model="m", client=client, json_mode=True)
    return provider, client, seen


def _engine_case() -> EvalCase:
    return _case(input="hello", expected={"n_intents": 1})


def test_kilo_connection_error_wrapped_no_retry_secret_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"boom {KEY}", request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    res = eval_engine(_engine_case(), {}, MetricBook(), provider=provider)
    assert len(seen) == 1 and provider.calls == 1
    assert provider.failed_responses == 1 and provider.successful_responses == 0
    assert provider.last_raw is None and provider.last_usage is None
    assert provider.last_complete_latency_ms is not None
    assert provider.last_provider_error_type == "ProviderError"
    assert KEY not in (provider.last_error or "") and "Bearer" not in (provider.last_error or "")
    assert res.provider_failure is True and res.schema_valid is False and res.raw_provider is None
    assert KEY not in json.dumps(res.__dict__, ensure_ascii=False, default=str)
    client.close()


def test_kilo_read_timeout_wrapped_no_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    with pytest.raises(ProviderError):
        provider.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 1 and provider.calls == 1 and provider.failed_responses == 1
    assert provider.last_provider_error_type == "ProviderError"
    assert provider.last_raw is None
    client.close()


def test_kilo_http_error_wrapped_no_body_no_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": KEY}}, request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    with pytest.raises(ProviderError) as excinfo:
        provider.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 1 and provider.calls == 1
    assert "status 500" in str(excinfo.value)
    assert KEY not in str(excinfo.value)
    assert provider.last_raw is None
    client.close()


def test_kilo_malformed_json_response_wrapped_no_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json</html>", request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    with pytest.raises(ProviderError, match="Invalid JSON"):
        provider.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 1 and provider.calls == 1 and provider.successful_responses == 0
    client.close()


def test_kilo_malformed_response_shape_wrapped_no_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []}, request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    with pytest.raises(ProviderError, match="Unexpected LLM response shape"):
        provider.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 1 and provider.calls == 1
    client.close()


def test_kilo_schema_validation_failure_not_provider_api_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": E2_RAW}}]}, request=request)

    kilo, client, seen = _kilo_with_transport(handler)
    provider = _Counting(kilo)
    res = eval_engine(_engine_case(), {}, MetricBook(), provider=provider)
    assert len(seen) == 1 and provider.calls == 1
    assert provider.successful_responses == 1 and provider.failed_responses == 0
    assert res.invalid_output is True and res.provider_failure is False and res.provider_api_ok is True
    assert res.json_parsing_ok is True and res.json_schema_ok is False and res.schema_valid is False
    assert res.metric_results["validation_error_category"] == "invalid_schema"
    client.close()


def test_kilo_invalid_url_wrapped_no_retry() -> None:
    kilo, client, seen = _kilo_with_transport(lambda request: httpx.Response(200, json={}), base_url="http://[::1")
    provider = _Counting(kilo)
    with pytest.raises(ProviderError, match="InvalidURL"):
        provider.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 0
    assert provider.calls == 1 and provider.failed_responses == 1 and provider.successful_responses == 0
    assert provider.last_raw is None and provider.last_usage is None
    assert provider.last_complete_latency_ms is not None
    assert provider.last_transport_latency_ms is None
    client.close()


def test_secret_redaction_and_accurate_counts_mock_provider_and_mock_transport() -> None:
    leaky = json.dumps({"intents": [], "api_key": "super-secret", "authorization": "Bearer tok", "token": KEY}, ensure_ascii=False)
    # MockProvider path
    mock_provider = _Counting(MockProvider(default_response=leaky))
    res = eval_engine(_case(expected={"n_intents": 0}), {}, MetricBook(), provider=mock_provider)
    blob = json.dumps(res.__dict__, ensure_ascii=False, default=str)
    assert mock_provider.calls == 1 and mock_provider.successful_responses == 1 and mock_provider.failed_responses == 0
    assert "super-secret" not in blob and "Bearer tok" not in blob and KEY not in blob
    assert (res.raw_provider or "").count("<redacted>") >= 2

    # httpx.MockTransport path: request count 1, response count 1, no retry, no secret output
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"language": "en", "intents": []})}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    kilo = _Counting(KiloProvider(api_key=KEY, base_url=KILO_BASE, model="m", client=client))
    kilo.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 1 and kilo.calls == 1 and kilo.successful_responses == 1 and kilo.failed_responses == 0
    assert kilo.last_usage == {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    assert seen[0].headers["authorization"].startswith("Bearer ")  # inspected locally, never printed
    assert KEY not in (kilo.last_raw or "")
    client.close()


def test_scrub_secrets_never_exposes_authorization_or_keys() -> None:
    leaky = '{"api_key":"super-secret","authorization":"Bearer tok","KILO_API_KEY":"x","nested":{"token":"t"}}'
    out = _scrub_secrets(leaky)
    assert "super-secret" not in out and "Bearer tok" not in out
    assert '"x"' not in out and '"t"' not in out
