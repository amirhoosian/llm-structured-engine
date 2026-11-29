"""OpenAI-compatible provider (real LLM communication; NOT simulated).

Speaks the OpenAI Chat Completions API via `openai.OpenAI`; any compatible
`base_url` works (OpenAI, Ollama, vLLM, LM Studio, Groq, OpenRouter, ...).
No credentials are stored in code; `api_key` comes from config (.env).
Sync (consistent with the rest of the engine).
"""

from __future__ import annotations

import openai

from provider import ChatMessage, ProviderError

__all__ = ["OpenAICompatibleProvider"]


class OpenAICompatibleProvider:
    """Thin synchronous wrapper around an OpenAI-compatible chat endpoint."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = 60.0,
        json_mode: bool = True,
        client: openai.OpenAI | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderError(
                "OPENAI_API_KEY is not set. Set it in `.env`, or use LLM_PROVIDER=mock for offline use."
            )
        self._model = model
        self._temperature = temperature
        self._json_mode = json_mode
        # `client` is injectable for testing; normally we build our own.
        self._client = client or openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete(self, messages: list[ChatMessage]) -> str:
        request: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if self._json_mode:
            # Ask for JSON mode; parser stays lenient + strict for providers that ignore it.
            request["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**request)
        except openai.OpenAIError as exc:
            raise ProviderError(f"LLM request failed: {exc}") from exc
        except Exception as exc:  # network/timeout/etc. surfaced by httpx
            raise ProviderError(f"LLM request failed: {exc}") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError) as exc:
            raise ProviderError(f"Unexpected LLM response shape: {response!r}") from exc

        if content is None or not content.strip():
            raise ProviderError("LLM returned an empty response.")
        return content
