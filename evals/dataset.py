"""Evaluation dataset schema validation + loading (Pydantic v2; no network).

Case kinds (reused from existing infra; a case may also carry `kind`):
  engine   — natural-language `input` + `context` + `expected`; `mock` for offline.
  datetime — `expression` + `context` + `expected` (deterministic; no provider).
  language — `input` + `expected_language`.
  parser   — `raw` + `expect_reject`.
  engine_reject — `input` + `mock_raw` (schema-invalid provider output rejected).

Persian dataset uses `kind="engine"`. Every case needs an explicit `expected`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

__all__ = ["CATEGORIES", "EvalCase", "dataset_version", "load_dataset"]

CATEGORIES = [
    "single_intent", "multiple_intents", "ambiguous", "missing_information", "requires_clarification",
    "persian_dates", "relative_datetime", "time_timezone", "numbers_entities", "informal_persian",
    "mixed_language", "conversational", "unsupported", "long_context", "negation_correction", "negative_no_invention",
]

KINDS = {"engine", "datetime", "language", "parser", "engine_reject"}


class EvalCase(BaseModel):
    id: str = Field(min_length=1)
    kind: str = "engine"
    category: str = "single_intent"
    input: str | None = None
    expression: str | None = None
    raw: str | None = None
    mock_raw: str | None = None
    language: str | None = None
    expected_language: str | None = None
    expect_reject: bool | None = None
    context: dict = Field(default_factory=dict)
    mock: dict | None = None
    expected: dict = Field(default_factory=dict)
    note: str = ""

    def validate_kind(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"case {self.id}: unknown kind {self.kind!r}")
        if self.kind == "engine" and self.input is None:
            raise ValueError(f"case {self.id}: engine case needs `input`")
        if self.kind == "engine" and not self.input.strip() and self.input != "":
            raise ValueError(f"case {self.id}: engine case needs non-empty `input`")
        if self.kind == "datetime" and self.expression is None:
            raise ValueError(f"case {self.id}: datetime case needs `expression` (may be empty)")
        if self.kind == "language" and self.expected_language is None:
            raise ValueError(f"case {self.id}: language case needs `expected_language`")


def load_dataset(path: str | Path) -> list[EvalCase]:
    p = Path(path)
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{i}: invalid JSON: {exc}") from exc
        case = EvalCase.model_validate(raw)
        case.validate_kind()
        if case.id in seen:
            raise ValueError(f"{p}:{i}: duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


def dataset_version(path: str | Path) -> str:
    """Stable content hash + name; no timestamps inside the artifact."""
    p = Path(path)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return f"{p.name}@{digest}"
