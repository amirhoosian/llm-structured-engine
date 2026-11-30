"""Test isolation: never read the developer's real `.env` provider/keys.

`Config.from_env` loads a local `.env` (no override of real env). To keep the
suite reliable + offline regardless of `.env` (e.g. LLM_PROVIDER=kilo), force
a clean baseline for every test. Individual tests may still override.

No test makes a real network request: the Kilo HTTP client is always exercised
through `httpx.MockTransport`.
"""

from __future__ import annotations

import pytest

_ENV_VARS = [
    "LLM_PROVIDER",
    "MOCK_RESPONSE",
    "KILO_API_KEY", "KILO_BASE_URL", "KILO_MODEL",
    "KILO_TEMPERATURE", "KILO_TIMEOUT", "KILO_JSON_MODE",
    "REFERENCE_DATETIME", "TIMEZONE",
]


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "mock")  # offline default; tests can override
    # Never read the developer's real `.env` during tests. The only tests that
    # exercise dotenv discovery (`tests/test_env_loading.py`) restore the real
    # loader explicitly and use temporary files.
    import llm_structured_engine.config as config_module

    monkeypatch.setattr(config_module, "_load_dotenv", lambda *args, **kwargs: False)
