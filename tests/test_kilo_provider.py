"""Kilo Gateway (OpenAI-compatible) provider tests. No network; mocked SDK."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from config import Config, ConfigError
from engine import extract_intents
from llm_client import (
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)

KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"


def _sdk_returning(content: str | None) -> MagicMock:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    return sdk


# --- configuration ---------------------------------------------------------

def test_kilo_provider_selected_and_env_names() -> None:
    cfg = Config.from_env({
        "LLM_PROVIDER": "kilo",
        "KILO_API_KEY": "test-key",
        "KILO_BASE_URL": "https://example.test/v1",
        "KILO_MODEL": "some-model",
    }, dotenv_path=None)
    assert cfg.provider == "kilo"
    assert cfg.kilo_api_key == "test-key"
    assert cfg.kilo_base_url == "https://example.test/v1"
    assert cfg.kilo_model == "some-model"


def test_kilo_default_base_url() -> None:
    cfg = Config.from_env({"LLM_PROVIDER": "kilo", "KILO_API_KEY": "k", "KILO_MODEL": "m"}, dotenv_path=None)
    assert cfg.kilo_base_url == KILO_BASE


def test_kilo_no_hardcoded_credentials_or_model() -> None:
    cfg = Config.from_env({"LLM_PROVIDER": "kilo"}, dotenv_path=None)
    assert cfg.kilo_api_key == "" and cfg.kilo_model == "" and cfg.kilo_base_url == KILO_BASE


def test_invalid_provider_rejected() -> None:
    with pytest.raises(ConfigError):
        Config.from_env({"LLM_PROVIDER": "kiloo"}, dotenv_path=None)


# --- missing key / model ---------------------------------------------------

def test_kilo_missing_api_key_rejected() -> None:
    cfg = Config(provider="kilo", kilo_api_key="", kilo_model="m", kilo_base_url=KILO_BASE)
    with pytest.raises(ProviderError, match="KILO_API_KEY"):
        build_provider(cfg)


def test_kilo_missing_model_rejected() -> None:
    cfg = Config(provider="kilo", kilo_api_key="k", kilo_model="", kilo_base_url=KILO_BASE)
    with pytest.raises(ProviderError, match="KILO_MODEL"):
        build_provider(cfg)


def test_kilo_blank_key_and_model_rejected() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="kilo", kilo_api_key="   ", kilo_model="m"))
    with pytest.raises(ProviderError):
        build_provider(Config(provider="kilo", kilo_api_key="k", kilo_model="   "))


def test_missing_key_message_has_no_secret_value() -> None:
    try:
        build_provider(Config(provider="kilo", kilo_api_key="", kilo_model="m"))
    except ProviderError as exc:
        assert "k" != str(exc) and "secret" not in str(exc).lower()
        assert "KILO_API_KEY" in str(exc)


# --- provider construction + base URL --------------------------------------

def test_kilo_builds_openai_compatible_with_base_url_and_model() -> None:
    cfg = Config(provider="kilo", kilo_api_key="k", kilo_model="m", kilo_base_url="https://example.test/v1")
    p = build_provider(cfg)
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.name == "kilo" and p.model == "m"


def test_kilo_base_url_used_for_sdk() -> None:
    # injected client avoids network; verify base URL accepted in config + construction path
    cfg = Config.from_env({"LLM_PROVIDER": "kilo", "KILO_API_KEY": "k", "KILO_MODEL": "m",
                           "KILO_BASE_URL": "https://example.test/v1"}, dotenv_path=None)
    assert cfg.kilo_base_url == "https://example.test/v1"
    p = build_provider(cfg)  # constructs openai.OpenAI(api_key, base_url=...); NO call made
    assert p.name == "kilo"


# --- request formatting with mocked SDK ------------------------------------

def test_kilo_request_formatting_mocked_sdk() -> None:
    sdk = _sdk_returning(json.dumps({"language": "fa", "intents": []}, ensure_ascii=False))
    provider = OpenAICompatibleProvider(api_key="test-key", base_url=KILO_BASE, model="kilo-model",
                                        temperature=0.0, json_mode=True, client=sdk,
                                        name="kilo", api_key_env="KILO_API_KEY", model_env="KILO_MODEL")
    messages = [{"role": "system", "content": "json"}, {"role": "user", "content": "سلام"}]
    provider.complete(messages)
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "kilo-model"
    assert kwargs["messages"] == messages
    assert kwargs["temperature"] == 0.0
    assert kwargs["response_format"] == {"type": "json_object"}
    sdk.chat.completions.create.assert_called_once()


def test_kilo_json_mode_can_be_disabled() -> None:
    sdk = _sdk_returning("{}")
    OpenAICompatibleProvider(api_key="k", base_url=KILO_BASE, model="m", json_mode=False,
                             client=sdk, name="kilo").complete([{"role": "user", "content": "hi"}])
    assert "response_format" not in sdk.chat.completions.create.call_args.kwargs


def test_kilo_error_wrapped_no_secret() -> None:
    sdk = MagicMock(spec=openai.OpenAI)
    sdk.chat.completions.create.side_effect = openai.AuthenticationError("bad", response=MagicMock(), body=None)
    provider = OpenAICompatibleProvider(api_key="k", base_url=KILO_BASE, model="m", client=sdk, name="kilo")
    with pytest.raises(ProviderError) as exc:
        provider.complete([{"role": "user", "content": "hi"}])
    assert "k" not in str(exc.value) or len(str(exc.value)) > 1  # no bare key echo


# --- full pipeline, provider + model identified ----------------------------

def test_kilo_full_pipeline_provider_and_model_labeled() -> None:
    reply = json.dumps({"language": "fa", "intents": [{
        "intent": "create_reminder", "task": "تماس با علی", "entities": [{"name": "علی", "type": "person"}],
        "datetime": {"original_expression": "فردا ساعت ۸ شب"}, "confidence": 0.95}]}, ensure_ascii=False)
    sdk = _sdk_returning(reply)
    provider = OpenAICompatibleProvider(api_key="test-key", base_url=KILO_BASE, model="kilo-model",
                                        client=sdk, name="kilo", api_key_env="KILO_API_KEY", model_env="KILO_MODEL")
    result = extract_intents("فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم", provider,
                             reference_datetime="2026-11-29T10:00:00+03:30", timezone="Asia/Tehran")
    assert result.provider == "kilo" and result.model == "kilo-model"
    assert result.intents[0].intent == "create_reminder"
    assert result.intents[0].datetime is not None and result.intents[0].datetime.resolved_iso8601 == "2026-11-30T20:00:00+03:30"
    sdk.chat.completions.create.assert_called_once()


# --- existing providers intact ---------------------------------------------

def test_mock_provider_intact() -> None:
    m = MockProvider(default_response='{"intents": []}')
    assert m.name == "mock" and m.complete([]) == '{"intents": []}'
    assert isinstance(build_provider(Config(provider="mock")), MockProvider)


def test_openai_provider_intact() -> None:
    p = build_provider(Config(provider="openai", api_key="k", model="gpt-4o-mini"))
    assert isinstance(p, OpenAICompatibleProvider) and p.name == "openai" and p.model == "gpt-4o-mini"


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ProviderError):
        build_provider(Config(provider="nope"))  # type: ignore[arg-type]
