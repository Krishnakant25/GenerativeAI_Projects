"""Request-path orchestration: routing → fallback chain → normalize → meter → trace.

This is the heart of step ⑤–⑦ of the architecture. Given an authorized request, it walks
the routing plan, calling each provider in turn until one succeeds, and returns a normalized
response plus the trace describing what happened. Phases 2+ insert circuit breakers, retries,
cache, and budget checks around this loop.
"""

from __future__ import annotations

import time
import uuid

from gateway.config import GatewayConfig
from gateway.providers.base import Provider, ProviderBadRequest, ProviderError
from gateway.routing import RoutingStrategy
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse, Usage
from gateway.tracing import Trace, TraceStore

# Per-attempt timeout budget (seconds). Made configurable per-provider in Phase 2.
DEFAULT_TIMEOUT_S = 30.0


class GatewayError(Exception):
    """No provider in the chain could satisfy the request."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class ChatService:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        strategy: RoutingStrategy,
        traces: TraceStore | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self._config = config
        self._providers = providers
        self._strategy = strategy
        self._traces = traces
        self._timeout_s = timeout_s

    async def complete(
        self, request: ChatCompletionRequest, key_name: str | None = None
    ) -> ChatCompletionResponse:
        started = time.perf_counter()
        trace = Trace(
            id=f"trace-{uuid.uuid4().hex[:24]}",
            model_class=request.model,
            key_name=key_name,
        )

        plan = self._strategy.plan(request.model, self._config)
        if not plan:
            self._finish_error(trace, started, f"unknown model class '{request.model}'")
            raise GatewayError(f"unknown model class '{request.model}'", status_code=404)

        last_error: Exception | None = None
        for depth, attempt in enumerate(plan):
            provider = self._providers.get(attempt.provider)
            trace.attempts.append(f"{attempt.provider}:{attempt.model}")
            if provider is None:
                last_error = GatewayError(f"provider '{attempt.provider}' not configured")
                continue

            try:
                result = await provider.complete(attempt.model, request, self._timeout_s)
            except ProviderBadRequest as exc:
                # The request itself is invalid; fallback won't help. Fail fast.
                self._finish_error(trace, started, str(exc), depth=depth)
                raise GatewayError(str(exc), status_code=400) from exc
            except ProviderError as exc:
                last_error = exc
                continue

            self._finish_success(trace, started, attempt, result, depth)
            return ChatCompletionResponse.of(request.model, result.content, result.usage)

        detail = f"all providers failed for '{request.model}': {last_error}"
        self._finish_error(trace, started, detail, depth=len(plan) - 1)
        raise GatewayError(detail, status_code=502)

    # -- trace finalization ------------------------------------------------

    def _finish_success(self, trace, started, attempt, result, depth) -> None:
        trace.provider_used = attempt.provider
        trace.provider_model = result.provider_model
        trace.fallback_depth = depth
        trace.prompt_tokens = result.usage.prompt_tokens
        trace.completion_tokens = result.usage.completion_tokens
        trace.cost_usd = self._cost(attempt.provider, result.usage)
        trace.latency_ms = (time.perf_counter() - started) * 1000
        trace.outcome = "success"
        self._emit(trace)

    def _finish_error(self, trace, started, error: str, depth: int = 0) -> None:
        trace.fallback_depth = depth
        trace.latency_ms = (time.perf_counter() - started) * 1000
        trace.outcome = "error"
        trace.error = error
        self._emit(trace)

    def _cost(self, provider: str, usage: Usage) -> float:
        price = self._config.price_for(provider)
        return (
            usage.prompt_tokens * price.input_per_mtok
            + usage.completion_tokens * price.output_per_mtok
        ) / 1_000_000

    def _emit(self, trace: Trace) -> None:
        if self._traces is not None:
            self._traces.record(trace)
