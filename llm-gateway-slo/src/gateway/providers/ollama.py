"""Local Ollama adapter (last-resort fallback, $0).

Uses Ollama's native ``/api/chat`` endpoint. Always available when the daemon is up,
so it anchors the bottom of every fallback chain.
"""

from __future__ import annotations

import httpx

from gateway.providers.base import (
    Provider,
    ProviderResult,
    ProviderTimeout,
    ProviderUnavailable,
)
from gateway.schemas import ChatCompletionRequest, Usage


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434"):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"))

    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        payload = {
            "model": model,
            "messages": [
                {"role": m.role, "content": m.content or ""} for m in request.messages
            ],
            "stream": False,
        }
        options = _options(request)
        if options:
            payload["options"] = options

        try:
            resp = await self._client.post("/api/chat", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"ollama: timed out after {timeout}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"ollama: transport error: {exc}") from exc

        if resp.status_code >= 500:
            raise ProviderUnavailable(f"ollama: {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise ProviderUnavailable(f"ollama: {resp.status_code}: {resp.text[:200]}")

        try:
            data = resp.json()
            content = data["message"]["content"]
        except (KeyError, ValueError) as exc:
            raise ProviderUnavailable("ollama: malformed response body") from exc

        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)
        return ProviderResult(
            content=content,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            provider_model=model,
            finish_reason="stop",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _options(request: ChatCompletionRequest) -> dict:
    opts = {}
    if request.temperature is not None:
        opts["temperature"] = request.temperature
    if request.top_p is not None:
        opts["top_p"] = request.top_p
    if request.max_tokens is not None:
        opts["num_predict"] = request.max_tokens
    return opts
