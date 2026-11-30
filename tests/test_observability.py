"""Phase 1 observability + scoring-audit diagnostics. Offline; no real provider; scoring unchanged."""

from __future__ import annotations

import json

from evals.dataset import EvalCase
from evals.metrics import MetricBook
from evals.report import redact, write_report
from evals.run_eval import _accuracy  # noqa: F401 - ensures evals.* import paths set up
from evals.scoring import CaseResult, _Counting, eval_engine
from llm_structured_engine.mock_provider import MockProvider
from llm_structured_engine.provider import ProviderError

CTX = {"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "Asia/Tehran"}


def _case(**kw) -> EvalCase:
    base = {"id": "c1", "kind": "engine", "category": "single_intent", "input": "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم",
                "context": CTX, "expected": {"intent_ids": ["create_reminder"], "n_intents": 1}}
    base.update(kw)
    return EvalCase(**base)


def _reply(intents: list) -> str:
    return json.dumps({"language": "fa", "intents": intents}, ensure_ascii=False)


def test_actual_structured_output_preserved() -> None:
    prov = MockProvider(default_response=_reply([{"intent": "create_reminder", "task": "تماس با علی",
                        "entities": [{"name": "علی", "type": "person"}], "datetime": {"original_expression": "فردا ساعت ۸ شب"}, "confidence": 0.95}]))
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    assert res.actual is not None
    assert res.actual["intents"][0]["intent"] == "create_reminder"
    assert res.actual["original_input"] == "فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم"
    assert res.actual["schema_version"] == "1.0"
    json.dumps(res.actual, ensure_ascii=False)  # JSON serializable


def test_raw_provider_preserved_when_available_and_redacted() -> None:
    raw = _reply([{"intent": "tell_joke", "task": "x"}])
    prov = _Counting(MockProvider(default_response=raw))
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    assert res.raw_provider is not None and json.loads(res.raw_provider)["intents"][0]["intent"] == "tell_joke"
    assert prov.last_raw == raw
    json.dumps(res.raw_provider, ensure_ascii=False)


def test_raw_provider_none_when_not_available() -> None:
    res = eval_engine(_case(), {}, MetricBook(), provider=MockProvider(default_response=_reply([])))
    assert res.raw_provider is None  # offline mock not wrapped; raw not silently invented


def test_secret_redaction_in_raw() -> None:
    leaky = json.dumps({"intents": [], "api_key": "super-secret", "note": "x", "authorization": "Bearer tok"}, ensure_ascii=False)
    prov = _Counting(MockProvider(default_response=leaky))
    res = eval_engine(_case(expected={"n_intents": 0}), {}, MetricBook(), provider=prov)
    s = json.dumps(res.__dict__, ensure_ascii=False, default=str)
    assert "super-secret" not in s and "Bearer tok" not in s
    assert "super-secret" not in (res.raw_provider or "") and "tok" not in (res.raw_provider or "").replace("<redacted>","")


def test_metric_results_individual() -> None:
    prov = MockProvider(default_response=_reply([{"intent": "tell_joke", "task": "x"}]))  # intent mismatch
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    m = res.metric_results
    assert m["schema_validity"] is True
    assert m["intent"]["predicted"] == ["tell_joke"] and m["intent"]["expected"] == ["create_reminder"]
    assert m["intent"]["fp"] == ["tell_joke"] and m["intent"]["fn"] == ["create_reminder"]
    assert "multi_intent" in m and "entities" in m and "datetime" in m and "clarification" in m
    assert "language" in m and "original_preserved" in m
    json.dumps(m, ensure_ascii=False)


def test_expected_vs_actual_diff() -> None:
    prov = MockProvider(default_response=_reply([{"intent": "tell_joke", "task": "x"}]))
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    eva = res.expected_vs_actual
    assert eva["intent_ids"]["expected"] == ["create_reminder"] and eva["intent_ids"]["actual"] == ["tell_joke"]
    assert eva["n_intents"]["expected"] == 1 and eva["n_intents"]["actual"] == 1
    json.dumps(eva, ensure_ascii=False)


def test_invented_diagnostics_rule_triggered() -> None:
    # no_fabricated_task + empty-task case where model invents a task -> applicable + violation + rule
    case = _case(id="inv", expected={"n_intents": 1, "no_fabricated_task": True}, input="جمعه ساعت ۸ یادم بنداز")
    prov = MockProvider(default_response=_reply([{"intent": "create_reminder", "task": "خرید شیر", "confidence": 0.8}]))
    res = eval_engine(case, {}, MetricBook(), provider=prov)
    inv = res.invented
    assert inv["applicable"] is True and inv["violation"] is True and inv["passed"] is False
    assert any("no_fabricated_task_or_task_empty" in r for r in inv["triggered_rules"])
    assert inv["invented_content"] is True
    assert inv["missing_information"] in (True, False)
    json.dumps(inv, ensure_ascii=False)


def test_invented_applicable_but_passed() -> None:
    case = _case(id="inv2", expected={"n_intents": 1, "no_fabricated_datetime": True})
    prov = MockProvider(default_response=_reply([{"intent": "create_reminder", "task": "x", "datetime": {"original_expression": "فردا ساعت ۸ شب"}}]))
    res = eval_engine(case, {}, MetricBook(), provider=prov)
    inv = res.invented
    assert inv["applicable"] is True and inv["violation"] is False and inv["passed"] is True
    assert inv["triggered_rules"] == []


def test_unsupported_vs_invented_vs_missing_explicit() -> None:
    case = _case(id="u", expected={"n_intents": 0, "no_fabricated_datetime": True}, input="همه فایل‌ها را پاک کن")
    prov = MockProvider(default_response=_reply([]))  # correctly no intent
    res = eval_engine(case, {}, MetricBook(), provider=prov)
    inv = res.invented
    assert inv["unsupported_intent"] is True and inv["invented_content"] is False
    assert inv["applicable"] is True and inv["violation"] is False
    assert "missing_information" in inv


def test_provider_failure_flag_separate_from_semantic() -> None:
    class Boom(MockProvider):
        def complete(self, messages):
            raise ProviderError("x")
    res = eval_engine(_case(), {}, MetricBook(), provider=_Counting(Boom()))
    assert res.provider_failure is True and res.invalid_output is False
    assert res.failures == ["provider_failure"] and res.actual is None
    json.dumps(res.metric_results, ensure_ascii=False)


def test_invalid_output_flag_separate() -> None:
    prov = _Counting(MockProvider(default_response="not json"))
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    assert res.invalid_output is True and res.provider_failure is False
    assert res.failures == ["invalid_output"] and res.actual is None


def test_scoring_semantics_unchanged() -> None:
    prov = MockProvider(default_response=_reply([{"intent": "create_reminder", "task": "x",
                        "entities": [], "datetime": {"original_expression": "فردا ساعت ۸ شب"}, "confidence": 0.9}]))
    book = MetricBook()
    res = eval_engine(_case(expected={"intent_ids": ["create_reminder"], "n_intents": 1, "no_fabricated_datetime": True}), {}, book, provider=prov)
    rep = book.report()
    # same aggregation as before; observability fields don't alter counts
    assert rep["counts"]["case_passed"] == 1 and rep["counts"]["schema_ok"] == 1
    assert rep["counts"]["intent_tp"] == 1
    assert res.passed is True


def test_report_json_serializable_and_no_secrets(tmp_path) -> None:
    prov = _Counting(MockProvider(default_response=_reply([{"intent": "tell_joke", "task": "x"}])))
    res = eval_engine(_case(), {}, MetricBook(), provider=prov)
    case_dict = {"id": res.id, "actual": res.actual, "raw_provider": res.raw_provider,
                 "metric_results": res.metric_results, "invented": res.invented, "expected_vs_actual": res.expected_vs_actual}
    safe = redact(case_dict)
    s = json.dumps(safe, ensure_ascii=False)
    assert "api_key" not in s and "authorization" not in s.lower() and "token" not in s.lower()
    p = write_report(safe, tmp_path / "r.json")
    json.loads(p.read_text(encoding="utf-8"))  # machine-readable round trip


def test_caseresult_serializable_via_dict() -> None:
    res = CaseResult(id="x", kind="engine", category="c", passed=False, failures=["f"], actual={"a": 1})
    json.dumps(res.__dict__, ensure_ascii=False)
