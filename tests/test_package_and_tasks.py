"""Tests for package imports, namespace isolation, and central text task APIs."""

from __future__ import annotations

import json

import httpx
import pytest

import llm_structured_engine
from llm_structured_engine import (
    ChatTurn,
    EngineError,
    KiloProvider,
    MockProvider,
    TextGenerationResult,
    generate_chat,
    summarize_text,
    translate_text,
)


def test_public_package_exports_and_no_top_level_config_shadowing() -> None:
    assert hasattr(llm_structured_engine, "extract_intents")
    assert hasattr(llm_structured_engine, "generate_chat")
    assert hasattr(llm_structured_engine, "summarize_text")
    assert hasattr(llm_structured_engine, "translate_text")
    assert llm_structured_engine.Config.__module__ == "llm_structured_engine.config"
    assert KiloProvider.__module__ == "llm_structured_engine.kilo_provider"


def test_generate_chat_with_mock_provider() -> None:
    provider = MockProvider(default_response="سلام! چطور می‌تونم کمکت کنم؟")
    result = generate_chat(
        [ChatTurn(role="system", content="sys"), ChatTurn(role="user", content="سلام")],
        provider,
    )
    assert isinstance(result, TextGenerationResult)
    assert result.text == "سلام! چطور می‌تونم کمکت کنم؟"
    assert result.provider == "mock"


def test_summarize_and_translate_with_mock_provider() -> None:
    provider = MockProvider(responses=["خلاصه کوتاه", "Hello world"])
    s = summarize_text("یک متن طولانی برای خلاصه‌سازی", provider, style="short")
    t = translate_text("سلام دنیا", "en", provider, target_label="انگلیسی")
    assert s.text == "خلاصه کوتاه"
    assert t.text == "Hello world"


def test_text_tasks_validate_empty_inputs() -> None:
    provider = MockProvider()
    with pytest.raises(EngineError):
        generate_chat([], provider)
    with pytest.raises(EngineError):
        summarize_text("   ", provider)
    with pytest.raises(EngineError):
        translate_text("   ", "en", provider)


def test_kilo_provider_text_task_disables_json_mode_and_captures_usage() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "Plain text answer"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    provider = KiloProvider(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        model="test-model",
        json_mode=True,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = generate_chat([ChatTurn(role="user", content="hi")], provider)
    assert res.text == "Plain text answer"
    assert res.provider == "kilo" and res.model == "test-model"
    assert res.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert "response_format" not in captured[0]
