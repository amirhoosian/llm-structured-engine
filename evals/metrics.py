"""Evaluation metrics. Pure functions; no network; confidence is NOT correctness.

Definitions (documented; see PROJECT_DOCUMENTATION.md):
- sets per case. Intent scoring is MULTI-LABEL: a case may expect several intents.
- precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean; empty/empty -> 1.0.
- counts are aggregated (micro) across cases for P/R/F1; accuracy = exact-set match rate.
- "unsupported/invented information rate" = cases where output is invalid OR a no-fabrication
  check fails (invented task/entity/datetime) OR an unsupported request yields an intent,
  divided by applicable cases. Lower is better.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "CATEGORIES_NOTE",
    "DIMENSIONS",
    "MetricBook",
    "prf",
]

DIMENSIONS = [
    "intent_detection_accuracy", "intent_precision", "intent_recall", "intent_f1",
    "multi_intent_accuracy", "entity_precision", "entity_recall", "entity_f1",
    "datetime_accuracy", "clarification_accuracy", "unsupported_invented_rate",
    "schema_validity_rate", "overall_case_pass_rate", "correction_accuracy",
]

CATEGORIES_NOTE = "Per-category breakdown keyed by case `category`."


def prf(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    """precision, recall, F1 for two sets. empty==empty -> 1.0."""
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    tp = len(predicted & expected)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(expected) if expected else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    total: int = 0
    correct: int = 0

    def p(self) -> float:
        return round(self.tp / (self.tp + self.fp), 4) if (self.tp + self.fp) else 1.0

    def r(self) -> float:
        return round(self.tp / (self.tp + self.fn), 4) if (self.tp + self.fn) else 1.0

    def f1(self) -> float:
        p, r = self.p(), self.r()
        return round(2 * p * r / (p + r), 4) if (p + r) else 0.0

    def acc(self) -> float:
        return round(self.correct / self.total, 4) if self.total else None  # type: ignore[return-value]


@dataclass
class MetricBook:
    """Accumulate per-case contributions; compute final scores."""

    intent: Counts = field(default_factory=Counts)
    entity: Counts = field(default_factory=Counts)
    multi_total: int = 0
    multi_correct: int = 0
    dt_total: int = 0
    dt_correct: int = 0
    clar_total: int = 0
    clar_correct: int = 0
    schema_total: int = 0
    schema_ok: int = 0
    case_total: int = 0
    case_passed: int = 0
    invented_total: int = 0
    invented_bad: int = 0
    correction_total: int = 0
    correction_correct: int = 0
    per_category: dict[str, Counts] = field(default_factory=dict)

    def cat(self, name: str) -> Counts:
        return self.per_category.setdefault(name, Counts())

    def add_intent(self, predicted: set[str], expected: set[str], category: str, case_ok: bool) -> None:
        self.intent.tp += len(predicted & expected)
        self.intent.fp += len(predicted - expected)
        self.intent.fn += len(expected - predicted)
        self.intent.total += 1
        self.intent.correct += int(predicted == expected)
        c = self.cat(category)
        c.tp += len(predicted & expected); c.fp += len(predicted - expected); c.fn += len(expected - predicted)
        c.total += 1; c.correct += int(case_ok)

    def add_entity(self, predicted: set[str], expected: set[str]) -> None:
        self.entity.tp += len(predicted & expected)
        self.entity.fp += len(predicted - expected)
        self.entity.fn += len(expected - predicted)

    def add_multi(self, predicted_count: int, expected_count: int, ids_match: bool) -> None:
        self.multi_total += 1
        self.multi_correct += int(predicted_count == expected_count and ids_match)

    def add_datetime(self, ok: bool) -> None:
        self.dt_total += 1; self.dt_correct += int(ok)

    def add_clarification(self, ok: bool) -> None:
        self.clar_total += 1; self.clar_correct += int(ok)

    def add_schema(self, ok: bool) -> None:
        self.schema_total += 1; self.schema_ok += int(ok)

    def add_case(self, passed: bool) -> None:
        self.case_total += 1; self.case_passed += int(passed)

    def add_invented(self, applicable: bool, bad: bool) -> None:
        if applicable:
            self.invented_total += 1; self.invented_bad += int(bad)

    def add_correction(self, ok: bool) -> None:
        """Separate correction/negation success from fabricated-content violations."""
        self.correction_total += 1; self.correction_correct += int(ok)

    def report(self) -> dict:
        def acc(num: int, den: int) -> float | None:
            return round(num / den, 4) if den else None
        return {
            "intent_detection_accuracy": acc(self.intent.correct, self.intent.total),
            "intent_precision": self.intent.p(), "intent_recall": self.intent.r(), "intent_f1": self.intent.f1(),
            "multi_intent_accuracy": acc(self.multi_correct, self.multi_total),
            "entity_precision": self.entity.p(), "entity_recall": self.entity.r(), "entity_f1": self.entity.f1(),
            "datetime_accuracy": acc(self.dt_correct, self.dt_total),
            "clarification_accuracy": acc(self.clar_correct, self.clar_total),
            "unsupported_invented_rate": acc(self.invented_bad, self.invented_total),
            "schema_validity_rate": acc(self.schema_ok, self.schema_total),
            "overall_case_pass_rate": acc(self.case_passed, self.case_total),
            "correction_accuracy": acc(self.correction_correct, self.correction_total),
            "counts": {
                "intent_tp": self.intent.tp, "intent_fp": self.intent.fp, "intent_fn": self.intent.fn,
                "entity_tp": self.entity.tp, "entity_fp": self.entity.fp, "entity_fn": self.entity.fn,
                "multi_total": self.multi_total, "multi_correct": self.multi_correct,
                "datetime_total": self.dt_total, "datetime_correct": self.dt_correct,
                "clarification_total": self.clar_total, "clarification_correct": self.clar_correct,
                "schema_total": self.schema_total, "schema_ok": self.schema_ok,
                "case_total": self.case_total, "case_passed": self.case_passed,
                "invented_total": self.invented_total, "invented_bad": self.invented_bad,
                "correction_total": self.correction_total, "correction_correct": self.correction_correct,
            },
            "per_category": {k: {"intent_accuracy": v.acc(), "intent_f1": v.f1(),
                                 "case_pass_rate": acc(v.correct, v.total), "n": v.total}
                             for k, v in sorted(self.per_category.items())},
        }
