"""Kilo Gateway provider tests using the real httpx client + MockTransport.

No network is used: every request is intercepted by ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from llm_structured_engine.config import Config, ConfigError
from llm_structured_engine.engine import extract_intents
from llm_structured_engine.kilo_provider import KiloProvider
from llm_structured_engine.llm_client import MockProvider, build_provider
from llm_structured_engine.provider import ProviderError

KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KEY = "test-key-do-not-log-123"


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok(content: str, usage: dict | None = None) -> httpx.Response:
    body: dict = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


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


def test_openai_provider_name_is_rejected() -> None:
    with pytest.raises(ConfigError):
        Config.from_env({"LLM_PROVIDER": "openai"}, dotenv_path=None)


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
        assert "KILO_API_KEY" in str(exc)
        assert "secret" not in str(exc).lower()


# --- provider construction -------------------------------------------------

def test_factory_builds_kilo_without_network() -> None:
    cfg = Config(provider="kilo", kilo_api_key="k", kilo_model="m", kilo_base_url="https://example.test/v1")
    p = build_provider(cfg)
    assert isinstance(p, KiloProvider)
    assert p.name == "kilo" and p.model == "m"


def test_factory_unknown_provider_rejected() -> None:
    with pytest.raises(ProviderError, match="mock, kilo"):
        build_provider(Config(provider="nope"))  # type: ignore[arg-type]


def test_kilo_uses_genuine_httpx_client() -> None:
    provider = build_provider(Config(provider="kilo", kilo_api_key="k", kilo_model="m"))
    try:
        assert isinstance(provider._client, httpx.Client)  # type: ignore[attr-defined]
        assert httpx.__name__ == "httpx"
    finally:
        provider.close()  # type: ignore[attr-defined]


# --- request construction + authentication --------------------------------

def test_request_url_headers_and_payload() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["json"] = json.loads(request.content)
        return _ok('{"intents": []}')

    provider = KiloProvider(
        api_key=KEY, base_url=KILO_BASE, model="kilo-model",
        temperature=0.2, json_mode=True, client=_client(handler),
    )
    messages = [{"role": "system", "content": "json"}, {"role": "user", "content": "سلام"}]
    assert provider.complete(messages) == '{"intents": []}'

    assert captured["method"] == "POST"
    assert captured["url"] == f"{KILO_BASE}/chat/completions"
    assert captured["headers"]["authorization"] == f"Bearer {KEY}"
    assert captured["json"] == {
        "model": "kilo-model",
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }


def test_base_url_trailing_slash_is_normalized() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return _ok("{}")

    provider = KiloProvider(api_key="k", base_url=f"{KILO_BASE}/", model="m", client=_client(handler))
    provider.complete([{"role": "user", "content": "hi"}])
    assert urls == [f"{KILO_BASE}/chat/completions"]


def test_json_mode_can_be_disabled_globally_and_per_call() -> None:
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return _ok("{}")

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", json_mode=False, client=_client(handler))
    provider.complete([{"role": "user", "content": "hi"}])
    provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
    assert "response_format" not in payloads[0]
    assert payloads[1]["response_format"] == {"type": "json_object"}


# --- HTTP errors / timeouts ------------------------------------------------

@pytest.mark.parametrize(("status", "needle"), [
    (401, "Authentication failed"),
    (403, "Authentication failed"),
    (429, "Rate limit exceeded"),
    (500, "status 500"),
    (503, "status 503"),
])
def test_http_errors_wrapped_without_body_or_key(status: int, needle: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"server echo {KEY}"}})

    provider = KiloProvider(api_key=KEY, base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError) as exc:
        provider.complete([{"role": "user", "content": "hi"}])
    msg = str(exc.value)
    assert needle in msg
    assert KEY not in msg
    assert "server echo" not in msg


def test_rate_limit_retry_after_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "7"})

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="retry after 7"):
        provider.complete([{"role": "user", "content": "hi"}])


def test_timeout_is_wrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    provider = KiloProvider(api_key=KEY, base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="timed out") as exc:
        provider.complete([{"role": "user", "content": "hi"}])
    assert KEY not in str(exc.value)


def test_connection_error_is_wrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="LLM request failed: ConnectError"):
        provider.complete([{"role": "user", "content": "hi"}])


# --- response parsing ------------------------------------------------------

def test_invalid_json_response_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json</html>")

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="Invalid JSON"):
        provider.complete([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("body", [
    {},
    {"choices": []},
    {"choices": [{}]},
    {"choices": [{"message": {}}]},
    {"choices": "nope"},
])
def test_unexpected_response_shape_rejected(body: dict) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="Unexpected LLM response shape"):
        provider.complete([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_content_rejected(content: str | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ok(content)  # type: ignore[arg-type]

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    with pytest.raises(ProviderError, match="empty"):
        provider.complete([{"role": "user", "content": "hi"}])


def test_usage_metadata_captured_and_reset_on_error() -> None:
    state = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["fail"]:
            return httpx.Response(500)
        return _ok("ok", usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    provider = KiloProvider(api_key="k", base_url=KILO_BASE, model="m", client=_client(handler))
    assert provider.complete([{"role": "user", "content": "hi"}]) == "ok"
    assert provider.last_usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    state["fail"] = True
    with pytest.raises(ProviderError):
        provider.complete([{"role": "user", "content": "hi"}])
    assert provider.last_usage is None


def test_no_secret_in_repr_or_errors() -> None:
    provider = KiloProvider(api_key=KEY, base_url=KILO_BASE, model="m")
    try:
        assert KEY not in repr(provider) and KEY not in str(provider)
    finally:
        provider.close()


# --- full pipeline ---------------------------------------------------------

def test_full_pipeline_provider_and_model_labeled() -> None:
    reply = json.dumps({"language": "fa", "intents": [{
        "intent": "create_reminder", "task": "تماس با علی", "entities": [{"name": "علی", "type": "person"}],
        "datetime": {"original_expression": "فردا ساعت ۸ شب"}, "confidence": 0.95}]}, ensure_ascii=False)

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _ok(reply)

    provider = KiloProvider(api_key=KEY, base_url=KILO_BASE, model="kilo-model", client=_client(handler))
    result = extract_intents("فردا ساعت ۸ شب یادم بنداز به علی زنگ بزنم", provider,
                             reference_datetime="2026-11-29T10:00:00+03:30", timezone="Asia/Tehran")
    assert calls["n"] == 1
    assert result.provider == "kilo" and result.model == "kilo-model"
    assert result.intents[0].intent == "create_reminder"
    assert result.intents[0].datetime is not None
    assert result.intents[0].datetime.resolved_iso8601 == "2026-11-30T20:00:00+03:30"


# --- mock provider remains intact -----------------------------------------

def test_mock_provider_intact() -> None:
    m = MockProvider(default_response='{"intents": []}')
    assert m.name == "mock" and m.complete([]) == '{"intents": []}'
    assert isinstance(build_provider(Config(provider="mock")), MockProvider)
