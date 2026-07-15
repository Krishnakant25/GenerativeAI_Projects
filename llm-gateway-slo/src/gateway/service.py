"""Request-path orchestration: routing → breaker → retry → fallback → normalize → meter → trace.

This is the heart of steps ⑤–⑦. Given an authorized request it walks the routing plan,
skipping providers whose circuit breaker is open, retrying transient faults on a provider
before falling over to the next, and returning a normalized response plus a trace of what
happened.

Reliability (Phase 2):
- **Per-provider circuit breakers** — an open breaker is skipped without a call (fail fast).
- **Retry with jittered backoff** — transient faults (timeout / 5xx) retried on the same
  provider up to the policy limit before fallback.
- **Rate-limit awareness** — a 429 trips the provider's breaker (honouring ``Retry-After``)
  so subsequent requests skip it instead of burning quota to rediscover the throttle.
- **Bad requests fail fast** — a 4xx that isn't 429 is the client's fault; no fallback.
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Callable

from gateway.cache import SemanticCache
from gateway.config import GatewayConfig
from gateway.providers.base import (
    Provider,
    ProviderBadRequest,
    ProviderError,
    ProviderRateLimited,
)
from gateway.reliability import CircuitBreaker, RetryPolicy
from gateway.routing import RoutingStrategy
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse, Usage
from gateway.tracing import Trace, TraceStore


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
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        cache: SemanticCache | None = None,
    ):
        self._config = config
        self._providers = providers
        self._strategy = strategy
        self._traces = traces
        self._cache = cache
        self._clock = clock
        self._rng = rng or random.Random()
        self._retry = RetryPolicy(
            max_attempts=config.retry.max_attempts,
            base_delay_s=config.retry.base_delay_s,
            max_delay_s=config.retry.max_delay_s,
        )
        self._breakers: dict[str, CircuitBreaker] = {}

    def breaker(self, provider: str) -> CircuitBreaker:
        """The breaker for a provider, created on first use from its config settings.
        One instance per provider, shared across requests for the process lifetime."""
        breaker = self._breakers.get(provider)
        if breaker is None:
            b = self._config.provider_settings(provider).breaker
            breaker = CircuitBreaker(
                fail_threshold=b.fail_threshold,
                window_s=b.window_s,
                cooldown_s=b.cooldown_s,
                clock=self._clock,
            )
            self._breakers[provider] = breaker
        return breaker

    async def complete(
        self,
        request: ChatCompletionRequest,
        key_name: str | None = None,
        cache_enabled: bool = True,
    ) -> ChatCompletionResponse:
        started = time.perf_counter()
        trace = Trace(
            id=f"trace-{uuid.uuid4().hex[:24]}",
            model_class=request.model,
            key_name=key_name,
        )

        # ④ Semantic cache — checked before any provider call. A hit costs one local
        # embedding and returns immediately; the embedding is reused on a miss.
        embedding = None
        use_cache = self._cache is not None and cache_enabled
        trace.cache_status = "off" if not use_cache else "miss"
        if use_cache:
            hit, embedding = await self._cache.lookup(request)
            if hit is not None:
                self._finish_cache_hit(trace, started, hit)
                return ChatCompletionResponse.of(request.model, hit.content, hit.usage)

        plan = self._strategy.plan(request.model, self._config)
        if not plan:
            self._finish_error(trace, started, f"unknown model class '{request.model}'")
            raise GatewayError(f"unknown model class '{request.model}'", status_code=404)

        last_error = "no providers attempted"
        for depth, attempt in enumerate(plan):
            provider = self._providers.get(attempt.provider)
            label = f"{attempt.provider}:{attempt.model}"
            if provider is None:
                trace.attempts.append(f"{label} [unconfigured]")
                last_error = f"provider '{attempt.provider}' not configured"
                continue

            breaker = self.breaker(attempt.provider)
            if not breaker.allow():
                trace.attempts.append(f"{label} [{breaker.state.value}]")
                last_error = f"provider '{attempt.provider}' circuit {breaker.state.value}"
                continue

            trace.attempts.append(label)
            try:
                result = await self._call_with_retry(provider, attempt.model, request, breaker)
            except ProviderBadRequest as exc:
                # The request itself is invalid; fallback won't help, and it's not a
                # provider-health signal, so the breaker is untouched. Fail fast.
                self._finish_error(trace, started, str(exc), depth=depth)
                raise GatewayError(str(exc), status_code=400) from exc
            except ProviderError as exc:
                last_error = str(exc)
                continue

            if use_cache and embedding is not None:
                await self._cache.insert(request, result.content, result.usage, embedding)
            self._finish_success(trace, started, attempt, result, depth)
            return ChatCompletionResponse.of(request.model, result.content, result.usage)

        detail = f"all providers failed for '{request.model}': {last_error}"
        self._finish_error(trace, started, detail, depth=len(plan) - 1)
        raise GatewayError(detail, status_code=502)

    async def _call_with_retry(
        self,
        provider: Provider,
        model: str,
        request: ChatCompletionRequest,
        breaker: CircuitBreaker,
    ):
        """Call one provider, retrying transient faults with jittered backoff. Returns a
        successful result or raises the last :class:`ProviderError` (so the caller falls
        over to the next provider). Updates the breaker as a side effect."""
        timeout = self._config.provider_settings(provider.name).timeout_s
        cooldown = self._config.provider_settings(provider.name).breaker.cooldown_s
        last_exc: ProviderError | None = None

        for i in range(self._retry.max_attempts):
            try:
                result = await provider.complete(model, request, timeout)
            except ProviderBadRequest:
                raise  # not retryable, not a health signal — bubble up to fail fast
            except ProviderRateLimited as exc:
                # Skip this provider until the rate limit clears; don't retry it now.
                deadline = self._clock() + (exc.retry_after or cooldown)
                breaker.throttle_until(deadline)
                raise
            except ProviderError as exc:
                breaker.on_failure()
                last_exc = exc
                if i < self._retry.max_attempts - 1:
                    await asyncio.sleep(self._retry.backoff(i, self._rng))
                    continue
                raise
            else:
                breaker.on_success()
                return result

        raise last_exc  # unreachable; loop either returns or raises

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

    def _finish_cache_hit(self, trace, started, hit) -> None:
        trace.cache_status = f"{hit.kind}_hit"  # exact_hit | semantic_hit
        trace.cache_similarity = hit.similarity
        trace.tokens_saved = hit.usage.total_tokens
        trace.prompt_tokens = hit.usage.prompt_tokens
        trace.completion_tokens = hit.usage.completion_tokens
        trace.provider_used = "cache"
        trace.cost_usd = 0.0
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
