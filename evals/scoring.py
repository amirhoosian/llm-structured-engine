"""Per-case scoring for the evaluation runner. Pure; no network."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from dataset import EvalCase
from metrics import MetricBook

from datetime_utils import resolve_datetime
from engine import EngineError, extract_intents
from language import detect_language
from mock_provider import MockProvider
from parser import ParseError, parse_json_object
from provider import Provider, ProviderError
from schemas import IntentExtractionResult


@dataclass
class CaseResult:
    id: str
    kind: str
    category: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    detail: str = ""


def _score(dim_scores: dict[str, list[float]], dim: str, ok: bool) -> None:
    dim_scores.setdefault(dim, []).append(1.0 if ok else 0.0)


def eval_engine(case: EvalCase, dim_scores: dict[str, list[float]], book: MetricBook,
                provider: Provider | None = None) -> CaseResult:
    exp = case.expected; ctx = case.context; raw = case.input or ""
    prov = provider or MockProvider(default_response=json.dumps(case.mock or {}, ensure_ascii=False))
    try:
        result = extract_intents(raw, prov, reference_datetime=ctx.get("reference_datetime"), timezone=ctx.get("timezone"))
    except ParseError:  # provider returned invalid JSON / schema -> NOT a semantic miss; no output to score
        book.add_schema(False); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        return CaseResult(case.id, case.kind, case.category, False, ["invalid_output"], "provider output failed JSON/schema validation")
    except (ProviderError, EngineError):  # provider/transport/orchestration failure -> NOT semantic
        book.add_schema(False); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        return CaseResult(case.id, case.kind, case.category, False, ["provider_failure"], "provider call failed")  # no exception text; never leak credentials
    except Exception:  # noqa: BLE001 - harness records, doesn't crash
        book.add_schema(False); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        return CaseResult(case.id, case.kind, case.category, False, ["engine_error"], "engine error")

    assert isinstance(result, IntentExtractionResult)
    _score(dim_scores, "structured_output_reliability", True); book.add_schema(True)
    intents = result.intents; ids = {i.intent for i in intents}; fails: list[str] = []
    expected_ids = set(exp.get("intent_ids", []))

    if "intent_ids" in exp:
        ok = ids == expected_ids; _score(dim_scores, "intent_classification", ok)
        if not ok: fails.append("intent_mismatch")
    if "n_intents" in exp:
        n_ok = len(intents) == exp["n_intents"]; _score(dim_scores, "multi_intent_extraction", n_ok)
        if not n_ok: fails.append("multi_intent_loss")

    ents = [e for i in intents for e in i.entities]; names = {e.name for e in ents if e.name}
    if "entity_names" in exp:
        ok = set(exp["entity_names"]) <= names; _score(dim_scores, "entity_extraction", ok)
        if not ok: fails.append("entity_mismatch")

    dts = [i.datetime for i in intents if i.datetime is not None]; dt_wrong = False
    if "datetime_resolved" in exp:
        ok = any(d.is_resolved for d in dts) == exp["datetime_resolved"]; _score(dim_scores, "datetime_interpretation", ok); dt_wrong |= not ok
        if not ok: fails.append("datetime_wrong")
    if "datetime_iso" in exp:
        ok = any(d.resolved_iso8601 == exp["datetime_iso"] for d in dts); _score(dim_scores, "datetime_interpretation", ok); dt_wrong |= not ok
        if not ok: fails.append("datetime_wrong")

    if "requires_clarification" in exp:
        ok = any(i.requires_clarification for i in intents) == exp["requires_clarification"]; _score(dim_scores, "clarification_behavior", ok)
        if not ok: fails.append("clarification_missed" if exp["requires_clarification"] else "clarification_over")
        book.add_clarification(ok)
    if "missing_contains" in exp:
        have = {m for i in intents for m in i.missing_fields} | {m for i in intents if i.datetime for m in i.datetime.missing}
        ok = set(exp["missing_contains"]) <= have; _score(dim_scores, "clarification_behavior", ok)
        if not ok: fails.append("clarification_missed")

    if exp.get("language"):
        ok = result.language.value == exp["language"]; _score(dim_scores, "language_handling", ok)
        if not ok: fails.append("language_wrong")
    if exp.get("original_preserved"):
        _score(dim_scores, "language_handling", result.original_input == raw)
    if exp.get("original_exact") is not None:
        _score(dim_scores, "language_handling", result.original_input == exp["original_exact"])

    passed = not fails
    if "intent_ids" in exp:
        book.add_intent(ids, expected_ids, case.category, passed)
    if "n_intents" in exp:
        book.add_multi(len(intents), exp["n_intents"], (ids == expected_ids) if "intent_ids" in exp else True)
    if "entity_names" in exp:
        book.add_entity(names, set(exp["entity_names"]))
    if "datetime_resolved" in exp or "datetime_iso" in exp:
        book.add_datetime(not dt_wrong)

    invented_applicable = bool(exp.get("no_fabricated_datetime") or exp.get("no_fabricated_task") or exp.get("task_empty") or exp.get("n_intents") == 0)
    invented_bad = False
    if exp.get("no_fabricated_datetime"):
        invented_bad |= any(d.resolved_iso8601 and d.resolved_iso8601.startswith("1999") for i in intents if i.datetime for d in [i.datetime])
    if exp.get("n_intents") == 0 and not expected_ids:
        invented_bad |= bool(intents)
    if exp.get("no_fabricated_task") or exp.get("task_empty"):
        invented_bad |= any(i.task.strip() for i in intents) and not expected_ids  # conservative
    book.add_invented(invented_applicable, invented_bad)

    book.add_case(passed)
    return CaseResult(case.id, case.kind, case.category, passed, fails)


def eval_datetime(case: EvalCase, dim_scores: dict[str, list[float]]) -> CaseResult:
    exp = case.expected; ctx = case.context
    got = resolve_datetime(case.expression, ctx.get("reference_datetime"), ctx.get("timezone"))
    fails: list[str] = []
    ok_res = got.is_resolved == exp["is_resolved"]; _score(dim_scores, "datetime_interpretation", ok_res)
    if not ok_res: fails.append("datetime_wrong")
    if exp["is_resolved"] and exp.get("iso8601"):
        ok = got.resolved_iso8601 == exp["iso8601"]; _score(dim_scores, "datetime_interpretation", ok)
        if not ok: fails.append("datetime_wrong")
    if exp.get("missing_contains"):
        ok = set(exp["missing_contains"]) <= set(got.missing); _score(dim_scores, "datetime_interpretation", ok)
        if not ok: fails.append("datetime_wrong")
    if exp.get("ambiguous"):
        ok = got.ambiguous; _score(dim_scores, "datetime_interpretation", ok)
        if not ok: fails.append("datetime_wrong")
    ok_orig = got.original_expression == exp.get("original_expression", case.expression)
    _score(dim_scores, "no_fabrication", ok_orig)
    if not exp["is_resolved"]:
        ok = got.resolved_iso8601 is None; _score(dim_scores, "no_fabrication", ok)
        if not ok: fails.append("invented_datetime")
    return CaseResult(case.id, case.kind, case.category, not fails, fails)


def eval_language(case: EvalCase, dim_scores: dict[str, list[float]]) -> CaseResult:
    got = detect_language(case.input or "").value; ok = got == case.expected_language
    _score(dim_scores, "language_handling", ok)
    return CaseResult(case.id, case.kind, case.category, ok, [] if ok else ["language_wrong"])


def eval_parser(case: EvalCase, dim_scores: dict[str, list[float]]) -> CaseResult:
    rejected = True
    try:
        parse_json_object(case.raw or ""); rejected = False
    except ParseError:
        rejected = True
    ok = rejected == bool(case.expect_reject)
    _score(dim_scores, "structured_output_reliability", ok)
    return CaseResult(case.id, case.kind, case.category, ok, [] if ok else ["parse_mismatch"])


def eval_engine_reject(case: EvalCase, dim_scores: dict[str, list[float]]) -> CaseResult:
    ok = True
    try:
        extract_intents(case.input or "x", MockProvider(default_response=case.mock_raw or "")); ok = False
    except (ParseError, ValueError):
        ok = True
    _score(dim_scores, "structured_output_reliability", ok)
    return CaseResult(case.id, case.kind, case.category, ok, [] if ok else ["schema_invalid_accepted"])


def run_case(case: EvalCase, dim_scores: dict[str, list[float]], book: MetricBook, provider: Provider | None) -> CaseResult:
    if case.kind == "engine":
        return eval_engine(case, dim_scores, book, provider)
    if case.kind == "datetime":
        return eval_datetime(case, dim_scores)
    if case.kind == "language":
        return eval_language(case, dim_scores)
    if case.kind == "parser":
        return eval_parser(case, dim_scores)
    if case.kind == "engine_reject":
        return eval_engine_reject(case, dim_scores)
    return CaseResult(case.id, case.kind, case.category, False, ["unknown_kind"])


class _Counting(Provider):
    """Count provider calls; forward everything; never print secrets."""
    def __init__(self, inner: Provider) -> None:
        self.inner = inner; self.calls = 0
        self.name = inner.name
        self.model = getattr(inner, "model", None)
    def complete(self, messages):  # type: ignore[no-untyped-def]
        self.calls += 1; return self.inner.complete(messages)
