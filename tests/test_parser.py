"""Tests for strict JSON object parsing + defined recovery + schema validation."""

from __future__ import annotations

import json

import pytest

from llm_structured_engine.parser import (
    ParseError,
    parse_intent_extraction_result,
    parse_json_object,
    parse_provider_extraction,
    recover_json_object,
)

VALID_OBJECT = json.dumps({"intents": [{"intent": "tell_joke", "task": "x", "confidence": 0.9}]})
RESULT_OBJECT = json.dumps({"original_input": "x", "language": "en", "intents": [], "status": "ok",
                            "warnings": [], "provider": "mock"})


# --- valid + recovery policy ---------------------------------------------

def test_plain_object() -> None:
    assert parse_json_object(VALID_OBJECT)["intents"][0]["intent"] == "tell_joke"


def test_whitespace_ok() -> None:
    assert parse_json_object(f"  \n {VALID_OBJECT} \t ")["intents"]


def test_unwrap_json_code_fence() -> None:
    assert parse_json_object(f"```json\n{VALID_OBJECT}\n```")["intents"]
    assert parse_json_object(f"```\n{VALID_OBJECT}\n```")["intents"]


def test_no_fragment_salvage_from_prose() -> None:
    with pytest.raises(ParseError):
        parse_json_object(f"Sure!\n{VALID_OBJECT}\nHope that helps.")


def test_nested_objects_and_braces_in_strings() -> None:
    nested = '{"a": {"b": 1}, "intents": []}'
    assert parse_json_object(nested) == json.loads(nested)
    tricky = '{"task": "use } and { inside", "intents": []}'
    assert parse_json_object(tricky)["task"].startswith("use")


# --- rejection: empty / invalid ------------------------------------------

@pytest.mark.parametrize("raw", ["", "   ", "\n\t", "```json\n```", "no json here"])
def test_empty_or_missing_rejected(raw: str) -> None:
    with pytest.raises(ParseError):
        parse_json_object(raw)


@pytest.mark.parametrize("raw", [
    "{not json}", '{"a":1,}', "{'a':1}", '{"a":1} trailing', "/*c*/{\"a\":1}",
    '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a":1', "```json\n{broken\n```",
])
def test_invalid_json_rejected(raw: str) -> None:
    with pytest.raises(ParseError):
        parse_json_object(raw)


# --- rejection: arrays + primitives when object required ------------------

@pytest.mark.parametrize("raw", [
    "[]", "[1,2,3]", f"[{VALID_OBJECT}]", f"```json\n[{VALID_OBJECT}]\n```",
    "[", "[1,]", '"just a string"', "'single'", "42", "3.14", "-1", "true", "false", "null",
    f"Sure! [{VALID_OBJECT}] done",  # prose-wrapped array rejected
])
def test_arrays_and_primitives_rejected(raw: str) -> None:
    with pytest.raises(ParseError):
        parse_json_object(raw)


def test_non_string_input_rejected() -> None:
    with pytest.raises(ParseError):
        parse_json_object(None)  # type: ignore[arg-type]


def test_recover_json_object_returns_object_string() -> None:
    out = recover_json_object(f"```json\n{VALID_OBJECT}\n```")
    assert json.loads(out)["intents"]


# --- schema validation ----------------------------------------------------

def test_parse_provider_extraction() -> None:
    p = parse_provider_extraction(VALID_OBJECT)
    assert p.intents[0].intent == "tell_joke"


def test_parse_provider_extraction_rejects_bad_schema() -> None:
    with pytest.raises(ParseError):
        parse_provider_extraction('{"intents": [{"intent": "x", "confidence": 2}]}')
    with pytest.raises(ParseError):
        parse_provider_extraction('{"intents": "not-a-list"}')


def test_parse_intent_extraction_result() -> None:
    r = parse_intent_extraction_result(RESULT_OBJECT)
    assert r.original_input == "x" and r.status.value == "ok"


def test_parse_intent_extraction_result_rejects_bad() -> None:
    with pytest.raises(ParseError):
        parse_intent_extraction_result('{"original_input":"x","status":"nope"}')
    with pytest.raises(ParseError):
        parse_intent_extraction_result('{"status":"ok"}')  # missing required original_input


def test_parse_structured_output_alias() -> None:
    from llm_structured_engine.parser import parse_structured_output
    assert parse_structured_output(RESULT_OBJECT).original_input == "x"
