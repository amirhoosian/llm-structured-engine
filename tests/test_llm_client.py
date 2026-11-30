"""Provider abstraction + factory + offline mock tests. No network."""

from __future__ import annotations

import pytest

from llm_structured_engine.config import Config
from llm_structured_engine.kilo_provider import KiloProvider
from llm_structured_engine.llm_client import MockProvider, build_provider
from llm_structured_engine.provider import Provider, ProviderError
from llm_structured_engine.tasks import generate_chat, summarize_text, translate_text

# --- offline mock provider -------------------------------------------------

def test_mock_default_safe_deterministic() -> None:
    m = MockProvider()
    assert m.name == "mock"
    msgs = [{"role": "user", "content": "x"}]
    first = m.complete(msgs)
    second = m.complete(msgs)
    assert first == second and "intents" in first and "language" in first
    assert len(m.calls) == 2


def test_mock_queue_fifo() -> None:
    m = MockProvider(responses=["a", "b"])
    assert m.complete([]) == "a" and m.complete([]) == "b"
    assert "intents" in m.complete([])  # queue drained -> safe default


def test_mock_single_string_and_default() -> None:
    assert MockProvider(responses="x").complete([]) == "x"
    assert MockProvider(default_response="D").complete([]) == "D"


def test_mock_responder_callable() -> None:
    m = MockProvider(responder=lambda messages: f"echo:{messages[-1]['content']}")
    assert m.complete([{"role": "user", "content": "hi"}]) == "echo:hi"


def test_mock_records_calls() -> None:
    m = MockProvider(default_response="{}")
    m.complete([{"role": "user", "content": "پیام"}])
    assert m.calls[0][0]["content"] == "پیام"


def test_mock_does_not_require_network_or_key() -> None:
    assert isinstance(MockProvider().complete([]), str)


def test_mock_is_a_provider() -> None:
    assert isinstance(MockProvider(), Provider)


# --- provider factory ------------------------------------------------------

def test_build_provider_mock() -> None:
    p = build_provider(Config(provider="mock"), mock_response="X")
    assert isinstance(p, MockProvider) and p.name == "mock"
    assert p.complete([]) == "X"


def test_build_provider_kilo_requires_key_and_model_but_no_network() -> None:
    with pytest.raises(ProviderError, match="KILO_API_KEY"):
        build_provider(Config(provider="kilo", kilo_api_key="", kilo_model="m"))
    with pytest.raises(ProviderError, match="KILO_MODEL"):
        build_provider(Config(provider="kilo", kilo_api_key="k", kilo_model=""))
    p = build_provider(Config(provider="kilo", kilo_api_key="k", kilo_model="m"))
    try:
        assert isinstance(p, KiloProvider) and p.name == "kilo" and p.model == "m"
    finally:
        p.close()  # type: ignore[attr-defined]


def test_build_provider_unknown() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="nope"))  # type: ignore[arg-type]


def test_kilo_without_httpx_extra_gives_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a base install (no `[kilo]` extra) without touching the real env.
    import sys

    monkeypatch.delitem(sys.modules, "llm_structured_engine.kilo_provider", raising=False)
    monkeypatch.setitem(sys.modules, "httpx", None)
    with pytest.raises(ProviderError, match="extra kilo"):
        build_provider(Config(provider="kilo", kilo_api_key="k", kilo_model="m"))


def test_build_provider_openai_is_gone() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="openai"))  # type: ignore[arg-type]


# --- text tasks use the provider contract ---------------------------------

def test_tasks_with_mock_provider() -> None:
    provider = MockProvider(responses=["hello", "summary", "bonjour"])
    assert generate_chat([{"role": "user", "content": "hi"}], provider).text == "hello"
    assert summarize_text("long text", provider).text == "summary"
    assert translate_text("hello", "fr", provider).text == "bonjour"


def test_tasks_capture_usage_when_provider_exposes_it() -> None:
    class UsageProvider(MockProvider):
        def complete(self, messages, *, json_mode=None):  # type: ignore[override]
            self.last_usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
            return "answer"

    result = generate_chat([{"role": "user", "content": "hi"}], UsageProvider())
    assert result.text == "answer"
    assert result.usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_tasks_disable_json_mode_for_plain_text() -> None:
    class JsonAwareProvider(MockProvider):
        def __init__(self) -> None:
            super().__init__(responses=["plain"])
            self.json_modes: list[bool | None] = []

        def complete(self, messages, *, json_mode=None):  # type: ignore[override]
            self.json_modes.append(json_mode)
            return super().complete(messages)

    provider = JsonAwareProvider()
    generate_chat([{"role": "user", "content": "hi"}], provider)
    assert provider.json_modes == [False]
