"""Provider abstraction tests: OpenAI-compatible + offline mock. No network."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from config import Config
from llm_client import (
    LLMClient,
    LLMError,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)

# --- OpenAI-compatible provider (mocked SDK; no network) -------------------

def _sdk_returning(content: str | None) -> MagicMock:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    return sdk


def test_openai_provider_returns_content_and_request_shape() -> None:
    sdk = _sdk_returning('{"intents": []}')
    provider = OpenAICompatibleProvider(api_key="k", base_url="http://x/v1", model="m",
                                        temperature=0.0, json_mode=True, client=sdk)
    assert provider.name == "openai"
    messages = [{"role": "system", "content": "json"}, {"role": "user", "content": "متن فارسی"}]
    assert provider.complete(messages) == '{"intents": []}'
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "m" and kwargs["messages"] == messages and kwargs["temperature"] == 0.0
    assert kwargs["response_format"] == {"type": "json_object"}


def test_json_mode_can_be_disabled() -> None:
    sdk = _sdk_returning("{}")
    OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", json_mode=False, client=sdk).complete(
        [{"role": "user", "content": "hi"}])
    assert "response_format" not in sdk.chat.completions.create.call_args.kwargs


def test_missing_api_key_rejected() -> None:
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(api_key="", base_url="http://x", model="m")
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(api_key="   ", base_url="http://x", model="m")


def test_openai_error_wrapped() -> None:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.side_effect = openai.OpenAIError("api down")
    with pytest.raises(ProviderError, match="LLM request failed"):
        OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", client=sdk).complete(
            [{"role": "user", "content": "hi"}])


def test_authentication_error_wrapped() -> None:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.side_effect = openai.AuthenticationError("bad", response=MagicMock(), body=None)
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", client=sdk).complete(
            [{"role": "user", "content": "hi"}])


def test_transport_error_wrapped() -> None:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.side_effect = ConnectionError("refused")
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", client=sdk).complete(
            [{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_content_raises(content: str | None) -> None:
    provider = OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", client=_sdk_returning(content))
    with pytest.raises(ProviderError, match="empty"):
        provider.complete([{"role": "user", "content": "hi"}])


# --- backward-compatible aliases ------------------------------------------

def test_llmclient_alias() -> None:
    assert LLMClient is OpenAICompatibleProvider
    assert LLMError is ProviderError


# --- offline mock provider -------------------------------------------------

def test_mock_default_safe_deterministic() -> None:
    m = MockProvider()
    assert m.name == "mock"
    msgs = [{"role": "user", "content": "x"}]
    first = m.complete(msgs); second = m.complete(msgs)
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


# --- provider factory ------------------------------------------------------

def test_build_provider_mock() -> None:
    p = build_provider(Config(provider="mock"), mock_response="X")
    assert isinstance(p, MockProvider) and p.name == "mock"


def test_build_provider_openai_requires_key_but_no_network() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="openai", api_key="", base_url="http://x", model="m"))
    p = build_provider(Config(provider="openai", api_key="k", base_url="http://x", model="m"))
    assert isinstance(p, OpenAICompatibleProvider) and p.name == "openai"  # no call made


def test_build_provider_unknown() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="nope"))  # type: ignore[arg-type]


def test_no_secret_leak_in_repr_or_errors() -> None:
    key = "super-secret-key-value"
    p = OpenAICompatibleProvider(api_key=key, base_url="http://127.0.0.1:1/v1", model="m")  # no network on construct
    assert key not in repr(p)
    try:
        OpenAICompatibleProvider(api_key="", base_url="http://x", model="m")
    except ProviderError as exc:
        assert key not in str(exc)
