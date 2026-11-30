"""Kilo Gateway provider - direct HTTP implementation.

The provider conforms to the :class:`Provider` protocol defined in ``provider.py``.
It sends a request to the Kilo Chat Completions endpoint using the genuine
third-party ``httpx`` client. All configuration is injected via the constructor;
a custom ``httpx.Client`` can be supplied for testing (for example with
``httpx.MockTransport``).

Security notes:
  * the API key is only sent in the ``Authorization: Bearer ...`` header;
  * error messages never include the key, request headers, or response bodies;
  * no request is made during construction or in tests.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Self

import httpx

from .provider import ChatMessage, Provider, ProviderError

__all__ = ["KiloProvider"]


class KiloProvider(Provider):
    """Concrete provider for the Kilo AI Gateway."""

    name = "kilo"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = 60.0,
        json_mode: bool = True,
        client: httpx.Client | None = None,
        api_key_env: str = "KILO_API_KEY",
        model_env: str = "KILO_MODEL",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderError(
                f"{api_key_env} is not set. Set it in `.env`, or use LLM_PROVIDER=mock for offline use."
            )
        if not model or not model.strip():
            raise ProviderError(
                f"{model_env} is not set. Set a provider-compatible model in `.env`."
            )
        if not base_url or not base_url.strip():
            raise ProviderError("KILO_BASE_URL is not set.")
        try:
            timeout_value = float(timeout)
            temperature_value = float(temperature)
        except (TypeError, ValueError) as exc:
            raise ProviderError("KILO_TIMEOUT and KILO_TEMPERATURE must be numeric.") from exc
        if not math.isfinite(timeout_value) or timeout_value <= 0:
            raise ProviderError("KILO_TIMEOUT must be a positive finite number of seconds.")
        if not math.isfinite(temperature_value):
            raise ProviderError("KILO_TEMPERATURE must be a finite number.")

        self.model = model.strip()
        self._api_key = api_key.strip()
        self._temperature = temperature_value
        self._json_mode = json_mode
        self._base_url = base_url.strip().rstrip("/")
        self.last_usage: dict[str, int] | None = None
        try:
            self._client = client or httpx.Client(timeout=timeout_value)
        except (ValueError, TypeError) as exc:
            raise ProviderError("KILO_TIMEOUT is invalid.") from exc
        self._owns_client = client is None

    # -- HTTP ---------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

    def _post(self, payload: Mapping[str, Any]) -> httpx.Response:
        """POST ``/chat/completions``; wrap transport failures safely."""
        url = f"{self._base_url}/chat/completions"
        try:
            resp = self._client.post(url, json=dict(payload), headers=self._headers())
        except httpx.TimeoutException as exc:
            raise ProviderError("LLM request timed out.") from exc
        except httpx.InvalidURL as exc:
            raise ProviderError("LLM request failed: InvalidURL.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"LLM request failed: {type(exc).__name__}.") from exc

        if resp.status_code in (401, 403):
            raise ProviderError("Authentication failed - check KILO_API_KEY.")
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            msg = "Rate limit exceeded"
            if retry_after:
                msg += f" (retry after {retry_after}s)"
            raise ProviderError(msg)
        if resp.status_code >= 400:
            # Deliberately do not echo the response body.
            raise ProviderError(f"LLM request failed with status {resp.status_code}.")
        return resp

    # -- Provider protocol --------------------------------------------------

    def complete(self, messages: list[ChatMessage], *, json_mode: bool | None = None) -> str:
        self.last_usage = None
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self._temperature,
        }
        use_json = self._json_mode if json_mode is None else json_mode
        if use_json:
            payload["response_format"] = {"type": "json_object"}

        resp = self._post(payload)

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError("Invalid JSON response from Kilo provider.") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "Unexpected LLM response shape: expected choices[0].message.content."
            ) from exc

        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            self.last_usage = {
                "prompt_tokens": _as_int(usage.get("prompt_tokens")),
                "completion_tokens": _as_int(usage.get("completion_tokens")),
                "total_tokens": _as_int(usage.get("total_tokens")),
            }
        else:
            self.last_usage = None

        if not isinstance(content, str) or not content.strip():
            raise ProviderError("LLM returned an empty response.")
        return content

    def close(self) -> None:
        """Close the internally-created HTTP client (no-op for injected clients)."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0
