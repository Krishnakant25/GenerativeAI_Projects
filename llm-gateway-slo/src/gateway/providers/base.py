"""Provider adapter interface and shared error taxonomy.

Adapters take an OpenAI-shaped request and return a normalized ``ProviderResult``.
They translate transport/HTTP faults into a small, uniform exception set so the routing
layer can make fallback decisions without knowing provider specifics.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from gateway.schemas import ChatCompletionRequest, Usage


@dataclass
class ProviderResult:
    """Normalized successful completion from a provider."""

    content: str
    usage: Usage
    provider_model: str
    finish_reason: str = "stop"


class ProviderError(Exception):
    """Base for provider faults that should trigger fallback to the next provider."""

    retryable: bool = True

    def __init__(self, message: str = "", *, retry_after: float | None = None):
        super().__init__(message)
        #: Seconds to wait before retrying this provider, if it told us (e.g. 429
        #: ``Retry-After``). Consumed by the circuit breaker to throttle proactively.
        self.retry_after = retry_after


class ProviderUnavailable(ProviderError):
    """Provider returned 5xx, connection error, or a malformed body."""


class ProviderTimeout(ProviderError):
    """Provider exceeded its per-call timeout budget."""


class ProviderRateLimited(ProviderError):
    """Provider returned 429 (or signalled quota exhaustion)."""


class ProviderBadRequest(ProviderError):
    """Provider rejected the request as invalid (4xx other than 429).

    Not retryable on another provider by default — the request itself is wrong.
    """

    retryable = False


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header value expressed in seconds. HTTP-date form is
    ignored (returns ``None``) — we fall back to the breaker's default cooldown then."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class Provider(abc.ABC):
    """One upstream LLM provider."""

    name: str

    @abc.abstractmethod
    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        """Run a chat completion against ``model`` on this provider.

        Raises a :class:`ProviderError` subclass on any failure.
        """

    async def aclose(self) -> None:  # noqa: B027  (optional override, intentionally concrete)
        """Release resources (e.g. the httpx client). Override if needed."""
