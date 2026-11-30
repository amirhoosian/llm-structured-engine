"""Subset selection + real-provider wiring + accurate API counting. Offline; fake provider."""

from __future__ import annotations

import json
from pathlib import Path

from evals.dataset import EvalCase, load_dataset
from evals.metrics import MetricBook
from evals.report import redact
from evals.run_eval import run
from evals.scoring import _Counting, eval_engine
from evals.subset import category_distribution, select_subset
from llm_structured_engine.mock_provider import MockProvider
from llm_structured_engine.provider import ProviderError

REPO = Path(__file__).resolve().parents[1]
PERSIAN = REPO / "evals" / "persian_dataset.jsonl"


def _cases() -> list[EvalCase]:
    return load_dataset(PERSIAN)


# --- deterministic subset + category diversity -----------------------------

def test_subset_deterministic_reproducible_ids() -> None:
    cases = _cases()
    a = select_subset(cases, 20, strategy="category_diverse", seed="x")
    b = select_subset(cases, 20, strategy="category_diverse", seed="x")
    assert [c.id for c in a] == [c.id for c in b]
    assert len(a) == 20
    assert [c.id for c in a] == sorted(c.id for c in a)  # stable order


def test_subset_category_diversity_preserved() -> None:
    full_cats = set(category_distribution(_cases()))
    sel = select_subset(_cases(), 20, strategy="category_diverse")
    dist = category_distribution(sel)
    assert len(sel) == 20
    assert len(dist) >= 12  # spans main categories, not first-N
    # round-robin: no category takes more than ~ceil(20/n) extra; at least many categories present
    assert max(dist.values()) <= 3
    assert set(dist) <= full_cats


def test_subset_first_strategy() -> None:
    cases = _cases()
    sel = select_subset(cases, 5, strategy="first")
    assert [c.id for c in sel] == [c.id for c in cases[:5]]


def test_subset_limit_none_returns_all_and_zero_returns_empty() -> None:
    assert len(select_subset(_cases(), None)) == len(_cases())
    assert select_subset(_cases(), 0) == []
    assert len(select_subset(_cases(), 10000)) == len(_cases())


def test_pilot_20_artifact() -> None:
    pilot = load_dataset(REPO / "evals" / "pilot_20.jsonl")
    assert len(pilot) == 20
    dist = category_distribution(pilot)
    assert len(dist) >= 12
    # reproducible: same as category-diverse selection
    regen = select_subset(_cases(), 20, strategy="category_diverse", seed="llm-structured-engine")
    assert [c.id for c in pilot] == [c.id for c in regen]


# --- real evaluation uses the ACTUAL selected provider ---------------------

def _engine_case(cid="c1", category="single_intent") -> EvalCase:
    return EvalCase(id=cid, kind="engine", category=category, input="فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم",
                    context={"reference_datetime": "2026-11-29T10:00:00+03:30", "timezone": "Asia/Tehran"},
                    expected={"intent_ids": ["create_reminder"], "n_intents": 1})


def test_real_mode_uses_actual_selected_provider_not_mock() -> None:
    # a provider whose output DIFFERS from case.mock; scoring must use provider output
    class WeirdProvider(MockProvider):
        def complete(self, messages):
            return json.dumps({"language": "fa", "intents": [{"intent": "tell_joke", "task": "x", "confidence": 0.5}]}, ensure_ascii=False)
    prov = _Counting(WeirdProvider())
    case = _engine_case()
    case.mock = {"language": "fa", "intents": [{"intent": "create_reminder", "task": "y"}]}  # would pass offline; ignored in real
    dim: dict = {}; book = MetricBook()
    res = eval_engine(case, dim, book, provider=prov)
    assert prov.calls == 1                      # real provider called once
    assert res.passed is False                  # scored against provider output, NOT case.mock
    assert "intent_mismatch" in res.failures


def test_api_call_counting_accurate() -> None:
    prov = _Counting(MockProvider(default_response=json.dumps({"language": "fa", "intents": []})))
    cases = [_engine_case(f"c{i}") for i in range(5)]
    rep = run(REPO / "evals" / "pilot_20.jsonl", mode="real_provider", provider_name="kilo",
              provider=prov, model="kilo-auto/free", cases=cases)
    assert prov.calls == 5
    assert rep["api_calls_made"] == 5           # accurate: one call per case, no silent retries
    assert prov.calls == 5


def test_failed_provider_calls_not_misreported_as_semantic() -> None:
    class Boom(MockProvider):
        def complete(self, messages):
            raise ProviderError("boom-secret-token-xyz")
    prov = _Counting(Boom())
    dim: dict = {}; book = MetricBook()
    res = eval_engine(_engine_case(), dim, book, provider=prov)
    assert res.passed is False
    assert res.failures == ["provider_failure"]        # NOT intent_mismatch / datetime_wrong / etc.
    assert "intent_mismatch" not in res.failures
    assert prov.calls == 1                              # exactly one call; no silent retry
    # no secret leaked: exception text is NOT propagated; generic message only
    assert "secret-token" not in res.detail and "boom" not in res.detail
    assert res.detail == "provider call failed"


def test_invalid_provider_output_not_semantic() -> None:
    prov = _Counting(MockProvider(default_response="not json at all"))
    dim: dict = {}; book = MetricBook()
    res = eval_engine(_engine_case(), dim, book, provider=prov)
    assert res.failures == ["invalid_output"]   # invalid output != semantic intent miss
    assert prov.calls == 1


def test_no_credentials_in_reports() -> None:
    out = redact({"provider": "kilo", "model": "kilo-auto/free", "KILO_API_KEY": "x",
                  "api_key": "x", "nested": {"token": "x", "ok": 1}})
    s = json.dumps(out)
    assert "KILO_API_KEY" not in s and "api_key" not in s and "token" not in s
    assert out["provider"] == "kilo" and out["model"] == "kilo-auto/free" and out["nested"]["ok"] == 1  # type: ignore[index]
