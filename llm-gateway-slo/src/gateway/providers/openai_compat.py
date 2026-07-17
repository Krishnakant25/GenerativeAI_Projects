"""Adapter for OpenAI-compatible providers (Groq, OpenRouter).

These expose ``/chat/completions`` with the OpenAI request/response shape, so a single
adapter covers them — only base URL, auth header, and price key differ.
"""

from __future__ import annotations

import httpx

from gateway.providers.base import (
    Provider,
    ProviderBadRequest,
    ProviderRateLimited,
    ProviderResult,
    ProviderTimeout,
    ProviderUnavailable,
    parse_retry_after,
)
from gateway.schemas import ChatCompletionRequest, Usage


class OpenAICompatProvider(Provider):
    def __init__(self, name: str, base_url: str, api_key: str):
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        payload = {
            "model": model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "stream": False,
            **request.passthrough_params(),
        }
        try:
            resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: timed out after {timeout}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"{self.name}: transport error: {exc}") from exc

        _raise_for_status(self.name, resp)

        try:
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            raw_usage = data.get("usage", {})
        except (KeyError, IndexError, ValueError) as exc:
            raise ProviderUnavailable(f"{self.name}: malformed response body") from exc

        return ProviderResult(
            content=content or "",
            usage=Usage(
                prompt_tokens=raw_usage.get("prompt_tokens", 0),
                completion_tokens=raw_usage.get("completion_tokens", 0),
                total_tokens=raw_usage.get("total_tokens", 0),
            ),
            provider_model=model,
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _raise_for_status(name: str, resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    detail = resp.text[:200]
    if resp.status_code == 429:
        raise ProviderRateLimited(
            f"{name}: 429 rate limited: {detail}",
            retry_after=parse_retry_after(resp.headers.get("retry-after")),
        )
    if resp.status_code >= 500:
        raise ProviderUnavailable(f"{name}: {resp.status_code}: {detail}")
    raise ProviderBadRequest(f"{name}: {resp.status_code}: {detail}")
