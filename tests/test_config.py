"""Environment-based configuration tests (no real credentials)."""

from __future__ import annotations

import pytest

from llm_structured_engine.config import DEFAULT_KILO_BASE_URL, Config, ConfigError


def test_default_provider_is_mock_no_key_needed() -> None:
    cfg = Config.from_env({}, dotenv_path=None)
    assert cfg.provider == "mock"
    assert cfg.kilo_api_key == ""  # not required for mock
    assert cfg.kilo_base_url == DEFAULT_KILO_BASE_URL
    assert cfg.kilo_model == ""
    assert cfg.temperature == 0.0 and cfg.timeout == 60.0 and cfg.json_mode is True


def test_kilo_provider_selected_key_read_not_hardcoded() -> None:
    cfg = Config.from_env({
        "LLM_PROVIDER": "kilo",
        "KILO_API_KEY": "k",
        "KILO_BASE_URL": "https://example.test/v1",
        "KILO_MODEL": "some-model",
        "KILO_TEMPERATURE": "0.2",
        "KILO_TIMEOUT": "30",
        "KILO_JSON_MODE": "false",
    }, dotenv_path=None)
    assert cfg.provider == "kilo" and cfg.kilo_api_key == "k"
    assert cfg.kilo_base_url == "https://example.test/v1" and cfg.kilo_model == "some-model"
    assert cfg.temperature == 0.2 and cfg.timeout == 30.0 and cfg.json_mode is False


def test_missing_api_key_not_raised_by_config_but_no_value() -> None:
    # config itself doesn't fabricate a key; provider construction enforces it
    cfg = Config.from_env({"LLM_PROVIDER": "kilo"}, dotenv_path=None)
    assert cfg.kilo_api_key == "" and cfg.kilo_model == ""


def test_invalid_provider_rejected() -> None:
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        Config.from_env({"LLM_PROVIDER": "wat"}, dotenv_path=None)


def test_openai_provider_is_rejected() -> None:
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        Config.from_env({"LLM_PROVIDER": "openai"}, dotenv_path=None)


def test_invalid_numbers_and_bool_rejected() -> None:
    with pytest.raises(ConfigError, match="KILO_TEMPERATURE"):
        Config.from_env({"KILO_TEMPERATURE": "hot"}, dotenv_path=None)
    with pytest.raises(ConfigError, match="KILO_TIMEOUT"):
        Config.from_env({"KILO_TIMEOUT": "-1"}, dotenv_path=None)
    with pytest.raises(ConfigError, match="KILO_JSON_MODE"):
        Config.from_env({"KILO_JSON_MODE": "maybe"}, dotenv_path=None)


def test_mock_response_env() -> None:
    cfg = Config.from_env({"MOCK_RESPONSE": "X"}, dotenv_path=None)
    assert cfg.mock_response == "X"


def test_no_secret_in_config_repr() -> None:
    cfg = Config(provider="kilo", kilo_api_key="super-secret-value", kilo_model="m")
    assert "super-secret-value" not in repr(cfg)
