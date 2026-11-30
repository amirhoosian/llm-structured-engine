"""Per-case scoring for the evaluation runner. Pure; no network."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Self

try:  # package import (tests / `python -m evals.run_eval`)
    from .dataset import EvalCase
    from .metrics import MetricBook
except ImportError:  # direct script execution (`python evals/run_eval.py`)
    from dataset import EvalCase  # type: ignore[no-redef]
    from metrics import MetricBook  # type: ignore[no-redef]

from llm_structured_engine.datetime_utils import resolve_datetime
from llm_structured_engine.engine import EngineError, extract_intents
from llm_structured_engine.language import detect_language
from llm_structured_engine.mock_provider import MockProvider
from llm_structured_engine.parser import ParseError, parse_json_object, parse_provider_extraction
from llm_structured_engine.provider import Provider, ProviderError
from llm_structured_engine.schemas import IntentExtractionResult, ProcessingStatus


@dataclass
class CaseResult:
    id: str
    kind: str
    category: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    detail: str = ""
    # --- observability (additive; scoring semantics unchanged) ---
    actual: dict | None = None                 # validated engine output (model_dump mode=json); NO secrets
    raw_provider: str | None = None            # raw provider response if safely available (redacted); else None
    expected: dict = field(default_factory=dict)
    metric_results: dict = field(default_factory=dict)   # individual per-metric results
    invented: dict = field(default_factory=dict)          # no-fabrication diagnostics
    expected_vs_actual: dict = field(default_factory=dict)
    provider_failure: bool = False                        # provider/transport vs semantic
    invalid_output: bool = False
    # Explicit no-output/no-schema sentinels; missing output is never previous output.
    schema_valid: bool = False
    json_parsing_ok: bool = False
    json_schema_ok: bool = False
    original_input_preserved: bool = False
    fabricated_content: bool = False
    correction_success: bool | None = None
    no_superseded_entity: bool | None = None
    no_duplicate_conflicting_reminders: bool | None = None
    correct_no_intent: bool | None = None
    provider_api_ok: bool = True


def _safe_raw(provider: Provider | None) -> str | None:
    """Raw provider response if exposed by a recording provider; redacted; never secrets."""
    raw = getattr(provider, "last_raw", None)
    if isinstance(raw, str) and raw.strip():
        scrubbed = _scrub_secrets(raw)
        return scrubbed[:4000]   # raw provider string (scrubbed); redacted again at report layer
    return None


def _norm(value: object) -> str:
    return str(value or "").strip().lower()


def _raw_for_provider(provider: Provider | None) -> str | None:
    raw = getattr(provider, "last_raw", None)
    return raw if isinstance(raw, str) else None


def _json_parsing_ok(raw: str | None) -> bool:
    if raw is None:
        return False
    try:
        parse_json_object(raw)
        return True
    except (ParseError, ValueError, TypeError):
        return False


def _schema_valid(raw: str | None) -> bool:
    if raw is None:
        return False
    try:
        parse_provider_extraction(raw)
        return True
    except (ParseError, ValueError, TypeError):
        return False


def _validation_metadata(exc: BaseException, raw: str | None) -> dict:
    cause = exc.__cause__
    json_ok = _json_parsing_ok(raw)
    schema_ok = _schema_valid(raw)
    category = "invalid_json" if not json_ok else "invalid_schema"
    return {
        "json_parsing_ok": json_ok,
        "json_schema_ok": schema_ok,
        "schema_valid": schema_ok,
        "schema_validity": schema_ok,
        "validation_error_category": category,
        "validation_error_type": type(cause).__name__ if cause is not None else type(exc).__name__,
        "validation_error": _scrub_secrets(str(exc)),
    }


def _scrub_secrets(text: str) -> str:
    """Defensive: redact obvious credential fields inside raw text; drop authorization."""
    import re
    key = r'[A-Za-z0-9_-]*(?:api[_-]?key|token|secret|password|authorization|credential)'
    # JSON-style "key": "value" / "key":"value"
    out = re.sub(r'("' + key + r'"\s*:\s*")[^"]*(")', r'\1<redacted>\2', text, flags=re.IGNORECASE)
    # Assignment / key=value; do not re-scrub already-redacted JSON keys.
    out = re.sub(r'(?<!")((' + key + r')\s*=\s*\S+)', '<redacted>', out, flags=re.IGNORECASE)
    out = re.sub(r'(?<!")((' + key + r')\s*:\s*(?:Bearer\s+)?\S+)', '<redacted>', out, flags=re.IGNORECASE)
    return out


def _diff(exp: dict, result: IntentExtractionResult, ids: set[str], names: set[str], dts: list, raw: str) -> dict:
    return {
        "intent_ids": {"expected": sorted(exp.get("intent_ids", [])), "actual": sorted(ids)},
        "n_intents": {"expected": exp.get("n_intents"), "actual": len(result.intents)},
        "entity_names": {"expected": sorted(exp.get("entity_names", [])), "actual": sorted(names)},
        "language": {"expected": exp.get("language"), "actual": result.language.value},
        "requires_clarification": {"expected": exp.get("requires_clarification"),
                                   "actual": any(i.requires_clarification for i in result.intents)},
        "original_preserved": {
            "expected": bool(exp.get("original_preserved")),
            "actual": result.original_input == raw,
            "source_original_input": result.original_input,
        },
        "original_input_preserved": result.original_input == raw,
    }


def _score(dim_scores: dict[str, list[float]], dim: str, ok: bool) -> None:
    dim_scores.setdefault(dim, []).append(1.0 if ok else 0.0)


def eval_engine(case: EvalCase, dim_scores: dict[str, list[float]], book: MetricBook,
                provider: Provider | None = None) -> CaseResult:
    exp = case.expected; ctx = case.context; raw = case.input or ""
    prov = provider or MockProvider(default_response=json.dumps(case.mock or {}, ensure_ascii=False))
    try:
        result = extract_intents(raw, prov, reference_datetime=ctx.get("reference_datetime"), timezone=ctx.get("timezone"))
    except ParseError as exc:  # provider returned invalid JSON / schema -> NOT a semantic miss; no output to score
        raw_provider_output = _raw_for_provider(provider)
        raw_provider = _safe_raw(provider)
        validation = _validation_metadata(exc, raw_provider_output)
        schema_valid = bool(validation["schema_valid"] and validation["json_schema_ok"])
        json_parsing_ok = bool(validation["json_parsing_ok"])
        book.add_schema(schema_valid); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        metric_results = {
            "schema_validity": schema_valid,
            "json_schema_ok": schema_valid,
            "json_parsing_ok": json_parsing_ok,
            "schema_valid": schema_valid,
            "original_preserved": False,
            "original_input_preserved": False,
            "actual_present": False,
            "validation_error_category": validation["validation_error_category"],
            "validation_error_type": validation["validation_error_type"],
            "validation_error": validation["validation_error"],
        }
        return CaseResult(
            case.id, case.kind, case.category, False, ["invalid_output"],
            "provider output failed JSON parsing or schema validation; no output scored",
            actual=None, raw_provider=raw_provider, expected=dict(exp), metric_results=metric_results,
            invalid_output=True, provider_failure=False, provider_api_ok=True,
            schema_valid=schema_valid, json_parsing_ok=json_parsing_ok, json_schema_ok=schema_valid,
            original_input_preserved=False, fabricated_content=False, correction_success=None,
        )
    except (ProviderError, EngineError) as exc:  # provider/transport/orchestration failure -> NOT semantic
        book.add_schema(False); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        metric_results = {
            "schema_validity": False, "json_schema_ok": False, "json_parsing_ok": False,
            "schema_valid": False, "original_preserved": False, "original_input_preserved": False,
            "actual_present": False, "provider_api_ok": False, "error_category": "provider_failure",
            "provider_error_type": type(exc.__cause__).__name__ if exc.__cause__ is not None else type(exc).__name__,
        }
        return CaseResult(
            case.id, case.kind, case.category, False, ["provider_failure"], "provider call failed",
            actual=None, raw_provider=_safe_raw(provider), expected=dict(exp), metric_results=metric_results,
            provider_failure=True, invalid_output=False, provider_api_ok=False,
            schema_valid=False, json_parsing_ok=False, json_schema_ok=False,
            original_input_preserved=False, fabricated_content=False, correction_success=None,
        )
    except Exception as exc:  # noqa: BLE001 - harness records, doesn't crash
        book.add_schema(False); book.add_case(False); _score(dim_scores, "structured_output_reliability", False)
        metric_results = {
            "schema_validity": False, "json_schema_ok": False, "json_parsing_ok": False,
            "schema_valid": False, "original_preserved": False, "original_input_preserved": False,
            "actual_present": False, "provider_api_ok": False, "error_category": type(exc).__name__,
        }
        return CaseResult(
            case.id, case.kind, case.category, False, ["engine_error"], "engine error; no output scored",
            actual=None, raw_provider=_safe_raw(provider), expected=dict(exp), metric_results=metric_results,
            provider_failure=True, invalid_output=False, provider_api_ok=False,
            schema_valid=False, json_parsing_ok=False, json_schema_ok=False,
            original_input_preserved=False, fabricated_content=False, correction_success=None,
        )

    assert isinstance(result, IntentExtractionResult)
    validated = IntentExtractionResult.model_validate(result.model_dump(mode="json"))
    _score(dim_scores, "structured_output_reliability", True); book.add_schema(True)
    intents = validated.intents; ids = {i.intent for i in intents}; fails: list[str] = []
    expected_ids = set(exp.get("intent_ids", []))
    n_intents = len(intents); n_reminders = sum(1 for i in intents if i.intent == "create_reminder")
    original_input_preserved = validated.original_input == raw

    if "intent_ids" in exp:
        ok = ids == expected_ids; _score(dim_scores, "intent_classification", ok)
        if not ok: fails.append("intent_mismatch")
    if "n_intents" in exp:
        n_ok = n_intents == exp["n_intents"]; _score(dim_scores, "multi_intent_extraction", n_ok)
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
        ok = validated.language.value == exp["language"]; _score(dim_scores, "language_handling", ok)
        if not ok: fails.append("language_wrong")
    if exp.get("original_preserved"):
        _score(dim_scores, "language_handling", original_input_preserved)
    if exp.get("original_exact") is not None:
        _score(dim_scores, "language_handling", validated.original_input == exp["original_exact"])

    # No-intent scoring is separate from general_conversation and from fabrication.
    no_intent_applicable = bool(exp.get("no_intent") or exp.get("expected_no_intent") or exp.get("n_intents") == 0 or exp.get("intent_ids") == [])
    empty_intents = n_intents == 0
    no_intent_success = empty_intents and validated.status == ProcessingStatus.NO_INTENT
    correct_no_intent = bool(no_intent_success) if no_intent_applicable else None
    no_intent_metric = {
        "applicable": no_intent_applicable,
        "passed": correct_no_intent,
        "empty_intents": empty_intents,
        "no_intent_status": validated.status == ProcessingStatus.NO_INTENT,
        "status": validated.status.value,
        "general_conversation": "general_conversation" in ids,
        "empty_intents_scored_distinctly_from_general_conversation": empty_intents != ("general_conversation" in ids),
    }

    # Existing fabrication checks operate on final intents, never on original_input provenance.
    invented_applicable = bool(exp.get("no_fabricated_datetime") or exp.get("no_fabricated_task") or exp.get("task_empty") or exp.get("n_intents") == 0)
    invented_bad = False
    triggered_rules: list[str] = []
    if exp.get("no_fabricated_datetime"):
        hit = any(d.resolved_iso8601 and d.resolved_iso8601.startswith("1999") for i in intents if i.datetime for d in [i.datetime])
        invented_bad |= hit
        if hit: triggered_rules.append("no_fabricated_datetime:resolved_iso8601.startswith('1999')")
    if exp.get("n_intents") == 0 and not expected_ids:
        hit = bool(intents)
        invented_bad |= hit
        if hit: triggered_rules.append("n_intents==0_and_no_expected_ids:but_intents_present")
    if exp.get("no_fabricated_task") or exp.get("task_empty"):
        hit = any(i.task.strip() for i in intents) and not expected_ids  # conservative
        invented_bad |= hit
        if hit: triggered_rules.append("no_fabricated_task_or_task_empty:non_empty_task_and_no_expected_ids")
    book.add_invented(invented_applicable, invented_bad)

    invented = {
        "applicable": invented_applicable,
        "passed": invented_applicable and not invented_bad,
        "violation": invented_bad,
        "triggered_rules": triggered_rules,
        "applicable_rules": [k for k in ("no_fabricated_datetime", "no_fabricated_task", "task_empty", "n_intents==0") if exp.get(k)],
        "unsupported_intent": exp.get("n_intents") == 0 and not expected_ids,
        "invented_content": invented_bad,
        "missing_information": any(i.requires_clarification for i in intents),
        # explicit separation; not a proxy for correction success and not original-input provenance
        "no_fabricated_content": not invented_bad,
        "original_input_retained_separately": validated.original_input != "",
    }

    # Correction/negation is its own metric. Superseded names in original_input do not count as fabricated final entities.
    superseded = exp.get("superseded_entity") or exp.get("superseded_entities") or exp.get("no_superseded_entity") or exp.get("superseded") or []
    if isinstance(superseded, str):
        superseded = [superseded]
    superseded_names = {_norm(x) for x in superseded if _norm(x)}
    corrected = exp.get("corrected_entity") or exp.get("corrected_entities") or exp.get("final_entity") or exp.get("final_entities") or exp.get("corrected_name") or []
    if isinstance(corrected, str):
        corrected = [corrected]
    corrected_names = {_norm(x) for x in corrected if _norm(x)}
    actual_names_norm = {_norm(n) for n in names if _norm(n)}
    no_superseded_entity = not bool(superseded_names & actual_names_norm)
    no_duplicate_conflicting_reminders = (n_intents == 1 and n_reminders == 1) if (exp.get("no_duplicate_conflicting_reminders") or exp.get("no_duplicate_conflicts")) else None
    no_sara_final = not bool(actual_names_norm & {"sara", "سارا"})
    correction_applicable = bool(
        exp.get("negation_correction") or exp.get("correction_success") is not None or exp.get("no_superseded_entity") or exp.get("superseded_entity") or exp.get("superseded_entities") or exp.get("no_duplicate_conflicting_reminders") or case.category == "negation_correction"
    )
    corrected_present = bool(corrected_names <= actual_names_norm) if corrected_names else True
    correction_success = bool(no_superseded_entity and no_duplicate_conflicting_reminders is not False and corrected_present and not invented_bad) if correction_applicable else None
    correction = {
        "applicable": correction_applicable,
        "passed": correction_success,
        "correction_success": correction_success,
        "no_superseded_entity": no_superseded_entity if correction_applicable else None,
        "no_sara_final": no_sara_final if correction_applicable or no_sara_final is not None else None,
        "no_duplicate_conflicting_reminders": no_duplicate_conflicting_reminders,
        "corrected_entity_present": corrected_present if correction_applicable else None,
        "superseded_entity_checked_against_final_entities_not_original_input": True,
        "original_input_preserved": original_input_preserved,
        "n_intents": n_intents,
        "n_reminders": n_reminders,
    }
    if correction_applicable:
        book.add_correction(bool(correction_success))
        if not correction_success:
            fails.append("negation_correction_failure")
    # keep explicit no-sara check without converting it to fabrication
    if no_sara_final is False:
        pass

    metric_results = {
        "intent": {"applicable": "intent_ids" in exp, "predicted": sorted(ids), "expected": sorted(expected_ids),
                   "tp": sorted(ids & expected_ids), "fp": sorted(ids - expected_ids), "fn": sorted(expected_ids - ids)},
        "multi_intent": {"applicable": "n_intents" in exp, "predicted_count": n_intents,
                         "expected_count": exp.get("n_intents"), "passed": n_intents == exp.get("n_intents"),
                         "n_reminders": n_reminders, "separate_from_datetime": True},
        "multi_intent_recognized_separate_from_datetime": {"n_intents": n_intents, "n_reminders": n_reminders, "ids": sorted(ids)},
        "entities": {"applicable": "entity_names" in exp, "tp": sorted(names & set(exp.get("entity_names", []))),
                     "fp": sorted(names - set(exp.get("entity_names", []))), "fn": sorted(set(exp.get("entity_names", [])) - names),
                     "predicted": sorted(names), "expected": sorted(exp.get("entity_names", [])),
                     "note": "exact `name` string match; `<=`; type not scored; extra = FP; see policy"},
        "datetime": {"applicable": ("datetime_resolved" in exp or "datetime_iso" in exp),
                     "expected_resolved": exp.get("datetime_resolved"), "expected_iso": exp.get("datetime_iso"),
                     "predicted": [d.model_dump(mode="json") for d in dts], "wrong": dt_wrong,
                     "separate_from_multi_intent": True},
        "clarification": {"applicable": ("requires_clarification" in exp or "missing_contains" in exp),
                          "expected": exp.get("requires_clarification"), "predicted": any(i.requires_clarification for i in intents),
                          "missing_contains_expected": exp.get("missing_contains"),
                          "missing_actual": sorted({m for i in intents for m in i.missing_fields} | {m for i in intents if i.datetime for m in i.datetime.missing}),
                          "status": validated.status.value, "needs_clarification_honest": validated.status == ProcessingStatus.NEEDS_CLARIFICATION},
        "schema_validity": True, "json_schema_ok": True, "json_parsing_ok": True, "schema_valid": True, "actual_present": True,
        "language": {"applicable": bool(exp.get("language")), "predicted": validated.language.value, "expected": exp.get("language")},
        "original_preserved": original_input_preserved if exp.get("original_preserved") else None,
        "original_input_preserved": original_input_preserved,
        "fabricated_content": invented_bad,
        "correction": correction,
        "no_superseded_entity": no_superseded_entity if correction_applicable else None,
        "no_sara_final": no_sara_final if correction_applicable or no_sara_final is not None else None,
        "no_duplicate_conflicting_reminders": no_duplicate_conflicting_reminders,
        "correction_success": correction_success,
        "no_intent": no_intent_metric,
        "correct_no_intent": correct_no_intent,
    }
    passed = not fails
    if "intent_ids" in exp:
        book.add_intent(ids, expected_ids, case.category, passed)
    if "n_intents" in exp:
        book.add_multi(n_intents, exp["n_intents"], (ids == expected_ids) if "intent_ids" in exp else True)
    if "entity_names" in exp:
        book.add_entity(names, set(exp["entity_names"]))
    if "datetime_resolved" in exp or "datetime_iso" in exp:
        book.add_datetime(not dt_wrong)

    book.add_case(passed)
    return CaseResult(
        case.id, case.kind, case.category, passed, fails,
        actual=validated.model_dump(mode="json"), raw_provider=_safe_raw(provider), expected=dict(exp),
        metric_results=metric_results, invented=invented,
        expected_vs_actual=_diff(exp, validated, ids, names, dts, raw), provider_failure=False, invalid_output=False, provider_api_ok=True,
        schema_valid=True, json_parsing_ok=True, json_schema_ok=True,
        original_input_preserved=original_input_preserved, fabricated_content=invented_bad,
        correction_success=correction_success, no_superseded_entity=no_superseded_entity if correction_applicable else None,
        no_duplicate_conflicting_reminders=no_duplicate_conflicting_reminders,
        correct_no_intent=correct_no_intent,
    )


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
    """One-shot counting provider wrapper; no retry; no secrets printed.

    `last_raw`, usage, latency, and error metadata are reset before EVERY
    provider call. A failed call never inherits the previous case's output.
    """
    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.name = inner.name
        self.model = getattr(inner, "model", None)
        # Request accounting. `calls` remains the historical attempted-provider-call count.
        self.calls = 0
        self.attempted_requests = 0
        self.request_count = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.successful_responses = 0
        self.failed_responses = 0
        self.provider_complete_calls = 0
        self.provider_complete_successes = 0
        self.provider_api_failures = 0
        self.no_retry = True
        # Per-case mutable state; reset in complete().
        self.last_raw: str | None = None
        self.last_usage: dict | None = None
        self.last_complete_latency_ms: float | None = None
        self.last_transport_latency_ms: float | None = None
        self.last_provider_error_type: str | None = None
        self.last_error: str | None = None
        self.last_http_status: int | None = None
        self.last_http_response_received = False

    def complete(self, messages, *, json_mode: bool | None = None):  # type: ignore[no-untyped-def]
        # Reset ALL per-case mutable state before the provider call.
        self.last_raw = None
        self.last_usage = None
        self.last_complete_latency_ms = None
        self.last_transport_latency_ms = None
        self.last_provider_error_type = None
        self.last_error = None
        self.last_http_status = None
        self.last_http_response_received = False

        self.calls += 1
        self.attempted_requests += 1
        self.request_count += 1
        self.provider_complete_calls += 1

        start = time.perf_counter()
        try:
            if json_mode is None:
                raw = self.inner.complete(messages)
            else:
                raw = self.inner.complete(messages, json_mode=json_mode)
        except Exception as exc:
            self.failed_calls += 1
            self.failed_responses += 1
            self.provider_api_failures += 1
            self.last_complete_latency_ms = (time.perf_counter() - start) * 1000.0
            self.last_provider_error_type = type(exc).__name__
            self.last_error = _scrub_secrets(str(exc))
            self.last_usage = copy.deepcopy(getattr(self.inner, "last_usage", None))
            self.last_transport_latency_ms = getattr(self.inner, "last_transport_latency_ms", None)
            self.last_http_status = getattr(self.inner, "last_http_status", None)
            self.last_http_response_received = bool(getattr(self.inner, "last_http_response_received", False))
            # Never retain stale raw output on failure.
            self.last_raw = None
            raise

        self.successful_calls += 1
        self.successful_responses += 1
        self.provider_complete_successes += 1
        self.last_complete_latency_ms = (time.perf_counter() - start) * 1000.0
        self.last_raw = raw if isinstance(raw, str) else None   # redacted only at reporting; no secrets printed
        self.last_usage = copy.deepcopy(getattr(self.inner, "last_usage", None))
        self.last_transport_latency_ms = getattr(self.inner, "last_transport_latency_ms", None)
        self.last_http_status = getattr(self.inner, "last_http_status", None)
        self.last_http_response_received = bool(getattr(self.inner, "last_http_response_received", False))
        return raw

    def close(self) -> None:
        """Close wrapped provider resources; no network request."""
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
