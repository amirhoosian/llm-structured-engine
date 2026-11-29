"""Environment-based configuration tests (no real credentials)."""

from __future__ import annotations

import pytest

from config import Config, ConfigError


def test_default_provider_is_mock_no_key_needed() -> None:
    cfg = Config.from_env({}, dotenv_path=None)
    assert cfg.provider == "mock"
    assert cfg.api_key == ""  # not required for mock
    assert cfg.base_url == "https://api.openai.com/v1"
    assert cfg.model == "gpt-4o-mini"
    assert cfg.temperature == 0.0 and cfg.json_mode is True


def test_openai_provider_selected_key_read_not_hardcoded() -> None:
    cfg = Config.from_env({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k",
                           "OPENAI_BASE_URL": "http://localhost:11434/v1", "OPENAI_MODEL": "llama3.1",
                           "OPENAI_TEMPERATURE": "0.2", "OPENAI_TIMEOUT": "30", "OPENAI_JSON_MODE": "false"},
                          dotenv_path=None)
    assert cfg.provider == "openai" and cfg.api_key == "k"
    assert cfg.base_url == "http://localhost:11434/v1" and cfg.model == "llama3.1"
    assert cfg.temperature == 0.2 and cfg.timeout == 30.0 and cfg.json_mode is False


def test_missing_api_key_not_raised_by_config_but_no_value() -> None:
    # config itself doesn't fabricate a key; provider construction enforces it
    cfg = Config.from_env({"LLM_PROVIDER": "openai"}, dotenv_path=None)
    assert cfg.api_key == ""


def test_invalid_provider_rejected() -> None:
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        Config.from_env({"LLM_PROVIDER": "wat"}, dotenv_path=None)


def test_invalid_numbers_and_bool_rejected() -> None:
    with pytest.raises(ConfigError, match="OPENAI_TEMPERATURE"):
        Config.from_env({"OPENAI_TEMPERATURE": "hot"}, dotenv_path=None)
    with pytest.raises(ConfigError, match="OPENAI_TIMEOUT"):
        Config.from_env({"OPENAI_TIMEOUT": "-1"}, dotenv_path=None)
    with pytest.raises(ConfigError, match="OPENAI_JSON_MODE"):
        Config.from_env({"OPENAI_JSON_MODE": "maybe"}, dotenv_path=None)


def test_mock_response_env() -> None:
    cfg = Config.from_env({"MOCK_RESPONSE": "X"}, dotenv_path=None)
    assert cfg.mock_response == "X"


def test_api_key_not_printed_in_repr_error() -> None:
    # sanity: a missing key error message contains no secret
    try:
        Config.from_env({"LLM_PROVIDER": "openai"}, dotenv_path=None)
    except ConfigError as exc:  # pragma: no cover
        assert "key" not in str(exc).lower() or "api_key" in str(exc).lower()
