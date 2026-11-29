"""Repeatable OFFLINE evaluation runner (no API key, no network, no real LLM).

Track 1 (deterministic engine evaluation): schema validation, original-input
preservation, intent normalization + fidelity, multi-intent preservation,
entity preservation, NO-FABRICATION, clarification logic, deterministic
datetime normalization, language detection, strict JSON parsing — using a
controlled MockProvider / pure functions. This measures ENGINE behavior, NOT
real language-model accuracy.

Track 2 (real language-model evaluation): semantic intent-classification
accuracy, entity-extraction quality, confidence calibration on real Persian /
English — NOT EVALUATED here (no real model / no credentials / no network).

Dataset: evals/dataset.jsonl (>=100 hand-designed cases). Metrics are computed,
never manufactured.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from datetime_utils import resolve_datetime
from engine import extract_intents
from language import detect_language
from mock_provider import MockProvider
from parser import ParseError, parse_json_object
from schemas import IntentExtractionResult

DIMS = [
    "intent_classification", "multi_intent_extraction", "entity_extraction",
    "datetime_interpretation", "clarification_behavior", "no_fabrication",
    "language_handling", "structured_output_reliability",
]
SEVERITY_ORDER = ["critical", "high", "medium", "low"]


@dataclass
class CaseResult:
    id: str
    kind: str
    category: str
    passed: bool
    scores: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    detail: str = ""


def _score(dim_scores: dict[str, list[float]], dim: str, ok: bool) -> None:
    dim_scores.setdefault(dim, []).append(1.0 if ok else 0.0)


def eval_engine(case: dict, dim_scores: dict[str, list[float]]) -> CaseResult:
    exp = case.get("expected", {})
    ctx = case.get("context", {})
    raw = case["input"]
    provider = MockProvider(default_response=json.dumps(case["mock"], ensure_ascii=False))
    try:
        result = extract_intents(raw, provider, reference_datetime=ctx.get("reference_datetime"),
                                 timezone=ctx.get("timezone"))
    except Exception as exc:  # noqa: BLE001 - eval harness records, doesn't crash
        return CaseResult(case["id"], case["kind"], case.get("category", ""), False,
                          failures=["engine_error"], detail=str(exc)[:200])

    assert isinstance(result, IntentExtractionResult)
    _score(dim_scores, "structured_output_reliability", True)
    intents = result.intents
    ids = {i.intent for i in intents}
    fails: list[str] = []

    if "intent_ids" in exp:
        ok = ids == set(exp["intent_ids"]); _score(dim_scores, "intent_classification", ok)
        if not ok: fails.append("intent_mismatch")
    if "n_intents" in exp:
        ok = len(intents) == exp["n_intents"]
        _score(dim_scores, "multi_intent_extraction", ok); _score(dim_scores, "intent_classification", ok)
        if not ok: fails.append("multi_intent_loss")
    if exp.get("original_preserved"):
        ok = result.original_input == raw; _score(dim_scores, "language_handling", ok)
        if not ok: fails.append("original_modified")
    if "original_exact" in exp:
        ok = result.original_input == exp["original_exact"]; _score(dim_scores, "language_handling", ok)
        if not ok: fails.append("original_modified")
    if "language" in exp:
        ok = result.language.value == exp["language"]; _score(dim_scores, "language_handling", ok)
        if not ok: fails.append("language_wrong")

    _score_entities(case, result, dim_scores, fails)
    _score_datetime(case, result, dim_scores, fails)
    _score_clarification(case, result, dim_scores, fails)
    _score_no_fabrication(case, result, dim_scores, fails)

    return CaseResult(case["id"], case["kind"], case.get("category", ""), not fails, failures=fails)


def _score_entities(case, result, dim_scores, fails) -> None:
    exp = case.get("expected", {})
    ents = [e for i in result.intents for e in i.entities]
    names = {e.name for e in ents if e.name}
    if "entity_names" in exp:
        ok = set(exp["entity_names"]) <= names; _score(dim_scores, "entity_extraction", ok)
        if not ok: fails.append("entity_mismatch")
    if "entity_types" in exp:
        ok = all(any(e.name == n and e.type.value == t for e in ents) for n, t in exp["entity_types"].items())
        _score(dim_scores, "entity_extraction", ok)
        if not ok: fails.append("entity_mismatch")


def _score_datetime(case, result, dim_scores, fails) -> None:
    exp = case.get("expected", {})
    dts = [i.datetime for i in result.intents if i.datetime is not None]
    if "datetime_resolved" in exp:
        ok = any(d.is_resolved for d in dts) == exp["datetime_resolved"]; _score(dim_scores, "datetime_interpretation", ok)
        if not ok: fails.append("datetime_wrong")
    if "datetime_iso" in exp:
        ok = any(d.resolved_iso8601 == exp["datetime_iso"] for d in dts); _score(dim_scores, "datetime_interpretation", ok)
        if not ok: fails.append("datetime_wrong")


def _score_clarification(case, result, dim_scores, fails) -> None:
    exp = case.get("expected", {})
    if "requires_clarification" in exp:
        ok = any(i.requires_clarification for i in result.intents) == exp["requires_clarification"]
        _score(dim_scores, "clarification_behavior", ok)
        if not ok: fails.append("clarification_missed" if exp["requires_clarification"] else "clarification_over")
    if "missing_contains" in exp:
        have = {m for i in result.intents for m in i.missing_fields}
        have |= {m for i in result.intents if i.datetime for m in i.datetime.missing}
        ok = set(exp["missing_contains"]) <= have; _score(dim_scores, "clarification_behavior", ok)
        if not ok: fails.append("clarification_missed")


def _score_no_fabrication(case, result, dim_scores, fails) -> None:
    exp = case.get("expected", {})
    checks: list[bool] = []
    if exp.get("task_empty"):
        checks.append(any(not i.task.strip() for i in result.intents))  # not fabricated
    if exp.get("no_fabricated_datetime"):
        # no invented timestamp: nothing resolved unless deterministic; no fake value
        checks.append(not any(d.resolved_iso8601 and d.resolved_iso8601.startswith("1999")
                              for i in result.intents if i.datetime for d in [i.datetime]))
        checks.append(all(d.resolved_iso8601 is not None or not d.is_resolved
                          for i in result.intents if i.datetime for d in [i.datetime]))
    if checks:
        ok = all(checks); _score(dim_scores, "no_fabrication", ok)
        if not ok: fails.append("invented_task" if exp.get("task_empty") else "invented_datetime")


def eval_datetime(case: dict, dim_scores: dict[str, list[float]]) -> CaseResult:
    exp = case["expected"]; ctx = case.get("context", {})
    got = resolve_datetime(case["expression"], ctx.get("reference_datetime"), ctx.get("timezone"))
    fails = []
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
    ok_orig = got.original_expression == exp.get("original_expression", case["expression"])
    _score(dim_scores, "no_fabrication", ok_orig)
    if not ok_orig: fails.append("original_modified")
    # no-fabrication: unresolved must have null iso
    if not exp["is_resolved"]:
        ok = got.resolved_iso8601 is None; _score(dim_scores, "no_fabrication", ok)
        if not ok: fails.append("invented_datetime")
    return CaseResult(case["id"], case["kind"], case.get("category", ""), not fails, failures=fails)


def eval_language(case: dict, dim_scores: dict[str, list[float]]) -> CaseResult:
    got = detect_language(case["input"]).value; ok = got == case["expected_language"]
    _score(dim_scores, "language_handling", ok)
    return CaseResult(case["id"], case["kind"], case.get("category", ""), ok, failures=[] if ok else ["language_wrong"])


def eval_parser(case: dict, dim_scores: dict[str, list[float]]) -> CaseResult:
    rejected = True
    try:
        parse_json_object(case["raw"]); rejected = False
    except ParseError:
        rejected = True
    ok = rejected == case["expect_reject"]
    _score(dim_scores, "structured_output_reliability", ok)
    return CaseResult(case["id"], case["kind"], case.get("category", ""), ok,
                      failures=[] if ok else ["parse_accepted_invalid" if case["expect_reject"] else "parse_rejected_valid"])


def eval_engine_reject(case: dict, dim_scores: dict[str, list[float]]) -> CaseResult:
    ok = True
    try:
        extract_intents(case["input"], MockProvider(default_response=case["mock_raw"]))
        ok = False
    except (ParseError, ValueError):
        ok = True
    _score(dim_scores, "structured_output_reliability", ok)
    return CaseResult(case["id"], case["kind"], case.get("category", ""), ok, failures=[] if ok else ["schema_invalid_accepted"])


def run(dataset_path: Path) -> dict:
    cases = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dim_scores: dict[str, list[float]] = {}
    results: list[CaseResult] = []
    for case in cases:
        kind = case["kind"]
        if kind == "engine": r = eval_engine(case, dim_scores)
        elif kind == "datetime": r = eval_datetime(case, dim_scores)
        elif kind == "language": r = eval_language(case, dim_scores)
        elif kind == "parser": r = eval_parser(case, dim_scores)
        elif kind == "engine_reject": r = eval_engine_reject(case, dim_scores)
        else: r = CaseResult(case.get("id", "?"), kind, "", False, failures=["unknown_kind"])
        results.append(r)

    total = len(results); passed = sum(1 for r in results if r.passed); failed = total - passed
    accuracy = {d: round(sum(v) / len(v), 4) if v else None for d, v in ((d, dim_scores.get(d, [])) for d in DIMS)}
    accuracy = {d: accuracy[d] for d in DIMS}
    fail_cats: dict[str, int] = {}
    for r in results:
        for f in r.failures:
            fail_cats[f] = fail_cats.get(f, 0) + 1
    representative = [{"id": r.id, "category": r.category, "failures": r.failures, "detail": r.detail}
                      for r in results if not r.passed][:8]
    return {
        "track1_deterministic_engine_evaluation": {
            "total_cases": total, "passed": passed, "failed": failed,
            "pass_rate": round(passed / total, 4) if total else None,
            "accuracy_per_dimension": accuracy,
            "failure_categories": dict(sorted(fail_cats.items(), key=lambda kv: -kv[1])),
            "representative_failures": representative,
            "note": "Engine + controlled mock fidelity; NOT real LLM semantic accuracy.",
        },
        "track2_real_language_model_evaluation": {
            "status": "NOT EVALUATED",
            "reason": "No real model / no API key / no external network. Semantic intent-classification accuracy, "
                      "entity-extraction quality, and confidence calibration on real Persian/English require a real LLM.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    here = Path(__file__).resolve().parent
    dataset = Path(argv[0]) if argv and not argv[0].startswith("-") else here / "dataset.jsonl"
    report = run(dataset)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
