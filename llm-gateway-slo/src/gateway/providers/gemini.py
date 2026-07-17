"""Google Gemini adapter (generativelanguage API), normalized to OpenAI shape.

Gemini's ``generateContent`` uses a different request/response schema than OpenAI:
roles are ``user``/``model``, messages are ``contents`` with ``parts``, and usage is
``usageMetadata``. We translate both directions here.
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

_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, api_key: str, base_url: str = _BASE):
        self._api_key = api_key
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"))

    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        contents, system = _to_gemini_contents(request)
        payload: dict = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        gen_cfg = _generation_config(request)
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        try:
            resp = await self._client.post(
                f"/models/{model}:generateContent",
                params={"key": self._api_key},
                json=payload,
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"gemini: timed out after {timeout}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"gemini: transport error: {exc}") from exc

        _raise_for_status(resp)

        try:
            data = resp.json()
            candidate = data["candidates"][0]
            content = "".join(
                part.get("text", "") for part in candidate["content"]["parts"]
            )
            meta = data.get("usageMetadata", {})
        except (KeyError, IndexError, ValueError) as exc:
            raise ProviderUnavailable("gemini: malformed response body") from exc

        return ProviderResult(
            content=content,
            usage=Usage(
                prompt_tokens=meta.get("promptTokenCount", 0),
                completion_tokens=meta.get("candidatesTokenCount", 0),
                total_tokens=meta.get("totalTokenCount", 0),
            ),
            provider_model=model,
            finish_reason=_map_finish(candidate.get("finishReason")),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _to_gemini_contents(request: ChatCompletionRequest) -> tuple[list[dict], str | None]:
    """Translate OpenAI messages to Gemini ``contents``; system prompts are hoisted out."""
    contents: list[dict] = []
    system_parts: list[str] = []
    for msg in request.messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        role = "model" if msg.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg.content or ""}]})
    system = "\n".join(system_parts) if system_parts else None
    return contents, system


def _generation_config(request: ChatCompletionRequest) -> dict:
    cfg = {}
    if request.temperature is not None:
        cfg["temperature"] = request.temperature
    if request.top_p is not None:
        cfg["topP"] = request.top_p
    if request.max_tokens is not None:
        cfg["maxOutputTokens"] = request.max_tokens
    return cfg


def _map_finish(reason: str | None) -> str:
    return {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason or "", "stop")


def _raise_for_status(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    detail = resp.text[:200]
    if resp.status_code == 429:
        raise ProviderRateLimited(
            f"gemini: 429 rate limited: {detail}",
            retry_after=parse_retry_after(resp.headers.get("retry-after")),
        )
    if resp.status_code >= 500:
        raise ProviderUnavailable(f"gemini: {resp.status_code}: {detail}")
    raise ProviderBadRequest(f"gemini: {resp.status_code}: {detail}")
