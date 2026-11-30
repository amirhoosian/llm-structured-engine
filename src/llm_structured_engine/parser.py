"""Strict JSON parsing + Pydantic validation, with a DEFINED recovery policy.

Top-level must be a JSON OBJECT. JSON arrays, primitives, empty, invalid JSON,
comments, trailing garbage, NaN/Infinity are rejected. No partial/fragment
salvage. Nothing malformed is hidden.

Recovery policy (well-defined + tested), applied in order to raw model text:
  1. Reject empty/whitespace-only.
  2. Strip surrounding whitespace.
  3. Unwrap a single fenced code block (```json ... ``` or ``` ... ```).
  4. Strict `json.loads`; require `dict`. NOTHING else is recovered.
  (No arbitrary fragment extraction; prose-wrapped / array-wrapped / trailing
  garbage / comments are NOT salvaged.)
"""

from __future__ import annotations

import json
import math
import re

from pydantic import ValidationError

from .schemas import IntentExtractionResult, ProviderExtraction, StructuredOutputError

__all__ = [
    "ParseError",
    "parse_intent_extraction_result",
    "parse_json_object",
    "parse_provider_extraction",
    "parse_structured_output",
    "recover_json_object",
]

# Re-export under the historical name.
ParseError = StructuredOutputError

_CODE_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*(?P<body>.*?)```\s*$", re.DOTALL)


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-JSON constant {value!r} is not allowed")


def _reject_non_finite(obj: object) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ParseError("Non-finite numbers (NaN/Infinity) are not allowed.")
    if isinstance(obj, dict):
        for v in obj.values():
            _reject_non_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _reject_non_finite(v)


def _loads_object(payload: str) -> dict:
    try:
        data = json.loads(payload, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Invalid JSON: {exc.msg} (line {exc.lineno} column {exc.colno}).") from exc
    except ValueError as exc:
        raise ParseError(f"Invalid JSON: {exc}.") from exc
    if not isinstance(data, dict):
        raise ParseError(f"Expected a JSON object at top level, got {type(data).__name__}.")
    _reject_non_finite(data)
    return data


def recover_json_object(raw: str) -> str:
    """Apply the defined recovery policy; return a JSON-object string."""
    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("Empty output; expected a JSON object.")

    text = raw.strip()
    fence = _CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group("body").strip()

    _loads_object(text)  # strict; raises ParseError; no fragment salvage
    return text


def parse_json_object(raw: str) -> dict:
    """Parse raw model output into a JSON object dict, with defined recovery."""
    return _loads_object(recover_json_object(raw))


def parse_provider_extraction(raw: str) -> ProviderExtraction:
    """Parse + validate provider output as `ProviderExtraction`."""
    try:
        return ProviderExtraction.model_validate(parse_json_object(raw))
    except ValidationError as exc:
        raise ParseError(f"Provider output failed schema validation:\n{exc}") from exc


def parse_intent_extraction_result(raw: str) -> IntentExtractionResult:
    """Parse + validate a complete `IntentExtractionResult` object."""
    try:
        return IntentExtractionResult.model_validate(parse_json_object(raw))
    except ValidationError as exc:
        raise ParseError(f"Output failed schema validation:\n{exc}") from exc


# Historical name.
parse_structured_output = parse_intent_extraction_result
