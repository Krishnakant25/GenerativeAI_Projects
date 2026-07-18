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

from gateway.admission import AdmissionController, ShedError
from gateway.alerts import Alerter
from gateway.budget import BudgetExceeded, BudgetLedger, Reservation
from gateway.cache import SemanticCache
from gateway.config import GatewayConfig, KeyPolicy
from gateway.pii import Redactor, restore
from gateway.providers.base import (
    Provider,
    ProviderBadRequest,
    ProviderError,
    ProviderRateLimited,
)
from gateway.ratelimit import RateLimiter
from gateway.reliability import CircuitBreaker, RetryPolicy
from gateway.routing import RoutingStrategy
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Usage
from gateway.tracing import Trace, TraceStore


class GatewayError(Exception):
    """The request could not be served (provider failure, budget, rate limit, or policy)."""

    def __init__(self, message: str, status_code: int = 502, retry_after_s: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s  # surfaces as a Retry-After header on shed (429)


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
        budget: BudgetLedger | None = None,
        rate_limiter: RateLimiter | None = None,
        alerter: Alerter | None = None,
    ):
        self._config = config
        self._providers = providers
        self._strategy = strategy
        self._traces = traces
        self._cache = cache
        self._budget = budget
        self._rate_limiter = rate_limiter
        self._alerter = alerter
        self._clock = clock
        self._rng = rng or random.Random()
        self._retry = RetryPolicy(
            max_attempts=config.retry.max_attempts,
            base_delay_s=config.retry.base_delay_s,
            max_delay_s=config.retry.max_delay_s,
        )
        self._breakers: dict[str, CircuitBreaker] = {}
        adm = config.admission
        self._admission = (
            AdmissionController(
                adm.max_concurrent,
                queue_limits=adm.queue_limits(),
                retry_after_s=adm.retry_after_s,
            )
            if adm.max_concurrent is not None
            else None
        )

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

    def all_breakers(self) -> dict[str, CircuitBreaker]:
        """Breakers for every configured provider (created on demand), for /metrics & /status."""
        for name in self._providers:
            self.breaker(name)
        return dict(self._breakers)

    async def complete(
        self,
        request: ChatCompletionRequest,
        key_name: str | None = None,
        cache_enabled: bool = True,
        policy: KeyPolicy | None = None,
    ) -> ChatCompletionResponse:
        """Run the full request path. When ``policy`` is given, its budget / rate-limit / PII /
        cache settings are enforced; the ``key_name``/``cache_enabled`` args are a lightweight
        path for callers (and tests) that don't carry a full policy."""
        if policy is not None:
            key_name = policy.name
            cache_enabled = policy.cache

        started = time.perf_counter()
        trace = Trace(
            id=f"trace-{uuid.uuid4().hex[:24]}",
            model_class=request.model,
            key_name=key_name,
        )

        # ② Rate limit (burst protection) — cheapest gate, before any accounting.
        rl = policy.rate_limit if policy is not None else None
        if self._rate_limiter is not None and rl is not None and not self._rate_limiter.allow(
            key_name, rl
        ):
            self._finish_error(trace, started, "rate limit exceeded", kind="client_error")
            raise GatewayError("rate limit exceeded", status_code=429)

        # ② Budget — reserve a request slot; an exhausted key is rejected before any provider call.
        reservation: Reservation | None = None
        if self._budget is not None and policy is not None:
            try:
                reservation = await self._budget.admit(key_name, policy.budget)
            except BudgetExceeded as exc:
                self._finish_error(trace, started, str(exc), kind="client_error")
                raise GatewayError(str(exc), status_code=429) from exc

        # ③ PII redaction (pre-egress) — mask before the prompt leaves; restore in the response.
        request, mapping = self._redact(request, policy)
        trace.pii_redacted = bool(mapping)
        if mapping and policy is not None and policy.pii.mode == "block":
            self._finish_error(trace, started, "request blocked: contains PII", kind="client_error")
            raise GatewayError("request blocked: contains PII", status_code=400)

        # ④ Semantic cache — checked before any provider call, on the redacted request.
        embedding = None
        use_cache = self._cache is not None and cache_enabled
        trace.cache_status = "off" if not use_cache else "miss"
        if use_cache:
            hit, embedding = await self._cache.lookup(request)
            if hit is not None:
                self._finish_cache_hit(trace, started, hit)
                await self._settle(reservation, 0, 0.0, policy)
                content = restore(hit.content, mapping)
                return ChatCompletionResponse.of(request.model, content, hit.usage)

        plan = self._strategy.plan(request, self._config)
        trace.routing_reason = plan.reason
        trace.policy_version = plan.policy_version
        if not plan.attempts:
            self._finish_error(
                trace, started, f"unknown model class '{request.model}'", kind="client_error"
            )
            raise GatewayError(f"unknown model class '{request.model}'", status_code=404)

        # ⑤ Admission — gates provider dispatch only, so policy checks and cache hits never
        # consume a slot. A shed is the gateway's explicit backpressure choice, traced as its
        # own outcome kind (excluded from availability like client_error, but reported).
        priority = policy.priority if policy is not None else "standard"
        if self._admission is not None:
            try:
                await self._admission.acquire(priority)
            except ShedError as exc:
                self._finish_error(trace, started, str(exc), kind="shed")
                raise GatewayError(
                    "gateway overloaded, retry later",
                    status_code=429,
                    retry_after_s=exc.retry_after_s,
                ) from exc
        try:
            last_error = "no providers attempted"
            for depth, attempt in enumerate(plan.attempts):
                provider = self._providers.get(attempt.provider)
                label = f"{attempt.provider}:{attempt.model}"
                if provider is None:
                    trace.attempts.append(f"{label} [unconfigured]")
                    last_error = f"provider '{attempt.provider}' not configured"
                    continue

                breaker = self.breaker(attempt.provider)
                was_closed = breaker.state.value == "closed"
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
                    self._finish_error(trace, started, str(exc), depth=depth, kind="client_error")
                    raise GatewayError(str(exc), status_code=400) from exc
                except ProviderError as exc:
                    last_error = str(exc)
                    await self._maybe_alert_breaker(attempt.provider, was_closed, breaker)
                    continue

                if use_cache and embedding is not None:
                    await self._cache.insert(
                        request, result.content, result.usage, embedding, group=key_name
                    )
                cost = self._cost(attempt.provider, result.usage)
                await self._settle(reservation, result.usage.total_tokens, cost, policy)
                self._finish_success(trace, started, attempt, result, depth)
                return ChatCompletionResponse.of(
                    request.model, restore(result.content, mapping), result.usage
                )

            detail = f"all providers failed for '{request.model}': {last_error}"
            self._finish_error(trace, started, detail, depth=len(plan.attempts) - 1)
            raise GatewayError(detail, status_code=502)
        finally:
            if self._admission is not None:
                self._admission.release()

    # -- policy helpers ----------------------------------------------------

    def _redact(
        self, request: ChatCompletionRequest, policy: KeyPolicy | None
    ) -> tuple[ChatCompletionRequest, dict[str, str]]:
        """Return a PII-redacted copy of the request plus the placeholder→value mapping.
        A shared Redactor threads placeholders across messages so restoration is unambiguous."""
        if policy is None or not policy.pii.enabled:
            return request, {}
        redactor = Redactor()
        new_messages = []
        for msg in request.messages:
            content = redactor.feed(msg.content) if msg.content else msg.content
            new_messages.append(ChatMessage(role=msg.role, content=content))
        if not redactor.found:
            return request, {}
        redacted = request.model_copy(update={"messages": new_messages})
        return redacted, dict(redactor.mapping)

    async def _settle(self, reservation, tokens, cost, policy) -> None:
        if reservation is None or self._budget is None or policy is None:
            return
        warned = await self._budget.settle(reservation, tokens, cost, policy.budget)
        if warned and self._alerter is not None:
            for dimension in warned:
                await self._alerter.budget_warning(policy.name, dimension)

    async def _maybe_alert_breaker(self, provider, was_closed, breaker) -> None:
        if self._alerter is not None and was_closed and breaker.state.value == "open":
            await self._alerter.breaker_opened(provider)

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

    def _finish_error(
        self, trace, started, error: str, depth: int = 0, kind: str = "provider_error"
    ) -> None:
        # ``provider_error`` counts against availability; ``client_error`` (budget, rate limit,
        # PII block, bad request) is the caller's fault and is excluded from the SLO.
        trace.fallback_depth = depth
        trace.latency_ms = (time.perf_counter() - started) * 1000
        trace.outcome = kind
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
