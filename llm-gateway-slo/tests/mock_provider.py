"""Configurable in-process mock provider — the backbone of the test suite.

Per ARCHITECTURE.md §4 and PLAN.md Phase 1, this harness simulates the failure modes real
providers exhibit (429s, 500s, timeouts, malformed bodies) so fallback, circuit-breaker,
and chaos behavior can be asserted deterministically without network or API keys.

Later phases drive this same mock under load (Locust) to inject failures during chaos runs.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from gateway.providers.base import (
    Provider,
    ProviderBadRequest,
    ProviderRateLimited,
    ProviderResult,
    ProviderTimeout,
    ProviderUnavailable,
)
from gateway.schemas import ChatCompletionRequest, Usage

# Behaviours a scripted mock response can take.
OK = "ok"
RATE_LIMIT = "rate_limit"
SERVER_ERROR = "server_error"
TIMEOUT = "timeout"
MALFORMED = "malformed"
BAD_REQUEST = "bad_request"

_FAILURES = {
    RATE_LIMIT: ProviderRateLimited,
    SERVER_ERROR: ProviderUnavailable,
    TIMEOUT: ProviderTimeout,
    MALFORMED: ProviderUnavailable,
    BAD_REQUEST: ProviderBadRequest,
}


@dataclass
class MockProvider(Provider):
    """A provider whose behavior is scripted.

    ``behaviors`` is an ordered list consumed one entry per ``complete`` call; once
    exhausted it repeats the last entry. This lets a test say "fail twice, then succeed".
    ``latency_s`` optionally delays each call to exercise timeout budgets.
    """

    name: str
    behaviors: list[str] = field(default_factory=lambda: [OK])
    reply: str = "mock reply"
    latency_s: float = 0.0
    retry_after: float | None = None  # attached to simulated 429s
    calls: int = 0

    def _next_behavior(self) -> str:
        if not self.behaviors:
            return OK
        idx = min(self.calls, len(self.behaviors) - 1)
        return self.behaviors[idx]

    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        behavior = self._next_behavior()
        self.calls += 1
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        if behavior == RATE_LIMIT:
            raise ProviderRateLimited(
                f"{self.name}: simulated rate_limit", retry_after=self.retry_after
            )
        if behavior in _FAILURES:
            raise _FAILURES[behavior](f"{self.name}: simulated {behavior}")
        return ProviderResult(
            content=self.reply,
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            provider_model=model,
        )

    async def aclose(self) -> None:
        return None
