"""Environment-based configuration. No hardcoded credentials.

Settings come from environment variables; a single local `.env` file is loaded
(dotenv) if present, without overriding real env vars. Provider selection:
LLM_PROVIDER=mock (default; offline, no API key) | openai (needs OPENAI_API_KEY).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

__all__ = ["PROVIDER_NAMES", "Config", "ConfigError"]

PROVIDER_NAMES = ("mock", "openai", "kilo")
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    provider: str = "mock"
    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    timeout: float = 60.0
    json_mode: bool = True
    mock_response: str | None = None
    # Kilo Gateway (OpenAI-compatible); used when provider == "kilo". No hardcoded credentials.
    kilo_api_key: str = ""
    kilo_base_url: str = "https://ai-gateway.kilo.ai/api/v1"
    kilo_model: str = ""

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        dotenv_path: str | os.PathLike[str] | None = ".env",
    ) -> Config:
        if env is None:
            if dotenv_path is not None:
                load_dotenv(dotenv_path)  # no-op if missing; does not override real env
            environ: Mapping[str, str] = os.environ
        else:
            environ = env

        provider = (environ.get("LLM_PROVIDER") or "mock").strip().lower() or "mock"
        if provider not in PROVIDER_NAMES:
            raise ConfigError(f"LLM_PROVIDER must be one of {PROVIDER_NAMES}, got {provider!r}.")

        # API key is read always but only REQUIRED when provider=openai at
        # provider-construction time (CLI --provider can override). Never hardcoded.
        api_key = (environ.get("OPENAI_API_KEY") or "").strip()

        base_url = (environ.get("OPENAI_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        model = (environ.get("OPENAI_MODEL") or "").strip() or DEFAULT_MODEL
        temperature = _float(environ.get("OPENAI_TEMPERATURE"), 0.0, "OPENAI_TEMPERATURE")
        timeout = _float(environ.get("OPENAI_TIMEOUT"), 60.0, "OPENAI_TIMEOUT")
        if timeout <= 0:
            raise ConfigError("OPENAI_TIMEOUT must be a positive number of seconds.")
        json_mode = _bool(environ.get("OPENAI_JSON_MODE"), True, "OPENAI_JSON_MODE")
        mock_response = environ.get("MOCK_RESPONSE") or None

        kilo_api_key = (environ.get("KILO_API_KEY") or "").strip()
        kilo_base_url = (environ.get("KILO_BASE_URL") or "").strip() or "https://ai-gateway.kilo.ai/api/v1"
        kilo_model = (environ.get("KILO_MODEL") or "").strip()

        return cls(
            provider=provider, api_key=api_key, base_url=base_url, model=model,
            temperature=temperature, timeout=timeout, json_mode=json_mode, mock_response=mock_response,
            kilo_api_key=kilo_api_key, kilo_base_url=kilo_base_url, kilo_model=kilo_model,
        )


def _float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc


def _bool(raw: str | None, default: bool, name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ConfigError(f"{name} must be a boolean, got {raw!r}.")
