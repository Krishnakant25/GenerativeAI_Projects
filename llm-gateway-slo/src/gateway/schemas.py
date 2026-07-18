"""OpenAI-compatible request/response schemas.

Only the subset the gateway needs is modeled. Fields we don't interpret are accepted
and passed through (``model_config extra="allow"``) so we stay compatible with SDK
clients that send more than we read.
"""

from __future__ import annotations

import time
import uuid

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | None = None


class ChatCompletionRequest(BaseModel):
    """Incoming OpenAI ``/v1/chat/completions`` request.

    ``model`` here is a gateway *model class* (e.g. ``chat-default``), resolved to a
    provider fallback chain by config — not a provider-specific model id.
    """

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stream: bool = False

    def passthrough_params(self) -> dict:
        """Sampling params to forward to providers, dropping unset ones."""
        params = {}
        for key in ("temperature", "max_tokens", "top_p"):
            value = getattr(self, key)
            if value is not None:
                params[key] = value
        return params


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str | None = None


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    """Normalized OpenAI ``chat.completion`` object returned to the client."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)

    @classmethod
    def of(cls, model: str, content: str, usage: Usage) -> ChatCompletionResponse:
        return cls(
            model=model,
            choices=[Choice(message=ChoiceMessage(content=content))],
            usage=usage,
        )


class EmbeddingsRequest(BaseModel):
    """Incoming OpenAI ``/v1/embeddings`` request. The gateway serves these from its own
    local embedder (the same model backing the semantic cache) at $0 — ``model`` is accepted
    for SDK compatibility but the response reports the embedder actually used."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[str]

    def texts(self) -> list[str]:
        return [self.input] if isinstance(self.input, str) else list(self.input)


class EmbeddingItem(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float]


class EmbeddingsResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingItem]
    model: str
    usage: Usage = Field(default_factory=Usage)


def error_body(message: str, err_type: str, code: str | None = None) -> dict:
    """OpenAI-shaped error envelope."""
    return {"error": {"message": message, "type": err_type, "code": code}}
