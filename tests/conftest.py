"""Test isolation: never read the developer's real `.env` provider/keys.

`Config.from_env` loads a local `.env` (no override of real env). To keep the
suite reliable + offline regardless of `.env` (e.g. LLM_PROVIDER=kilo), force
a clean baseline for every test. Individual tests may still override.
"""

from __future__ import annotations

import pytest

_ENV_VARS = [
    "LLM_PROVIDER",
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_TEMPERATURE",
    "OPENAI_TIMEOUT", "OPENAI_JSON_MODE", "MOCK_RESPONSE",
    "KILO_API_KEY", "KILO_BASE_URL", "KILO_MODEL",
    "REFERENCE_DATETIME", "TIMEZONE",
]


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "mock")  # offline default; tests can override
    # Explicitly EMPTY provider key: `.env` loading never overrides real env vars,
    # so a real project `.env` key can't leak into tests or trigger network calls.
    monkeypatch.setenv("OPENAI_API_KEY", "")
