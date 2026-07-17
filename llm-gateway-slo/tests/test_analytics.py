"""SLO analytics over synthetic traces: availability, quantiles, cache, per-provider."""

import uuid

from gateway.analytics import Analytics
from gateway.tracing import Trace


def _trace(outcome, provider=None, latency=100.0, cache="miss", saved=0, cost=0.0, depth=0):
    return Trace(
        id=f"t-{uuid.uuid4().hex[:12]}",
        model_class="chat-default",
        provider_used=provider,
        fallback_depth=depth,
        cache_status=cache,
        tokens_saved=saved,
        cost_usd=cost,
        latency_ms=latency,
        outcome=outcome,
    )


async def _write(store, traces):
    for t in traces:
        store.record(t)
    await store.flush()


async def test_availability_excludes_client_errors(trace_store):
    await _write(trace_store, [
        _trace("success", "groq"),
        _trace("success", "groq"),
        _trace("provider_error"),
        _trace("client_error"),  # must not count against availability
        _trace("client_error"),
    ])
    s = await Analytics(trace_store.db_path).summary(window_s=10_000)
    assert s.total == 5
    assert s.success == 2 and s.provider_error == 1 and s.client_error == 2
    assert s.valid_requests == 3
    assert s.availability == 2 / 3


async def test_latency_quantiles_over_successes(trace_store):
    await _write(trace_store, [_trace("success", "groq", latency=float(x)) for x in range(1, 101)])
    s = await Analytics(trace_store.db_path).summary(window_s=10_000)
    assert s.latency_p50_ms == 51.0
    assert s.latency_p95_ms == 96.0
    assert s.latency_p99_ms == 100.0


async def test_cache_and_cost_aggregation(trace_store):
    await _write(trace_store, [
        _trace("success", "cache", cache="exact_hit", saved=30),
        _trace("success", "cache", cache="semantic_hit", saved=20),
        _trace("success", "groq", cost=0.002),
        _trace("success", "groq", cost=0.004),
    ])
    s = await Analytics(trace_store.db_path).summary(window_s=10_000)
    assert s.cache_hits == 2
    assert s.cache_hit_ratio == 0.5
    assert s.tokens_saved == 50
    assert abs(s.cost_usd_total - 0.006) < 1e-9
    assert abs(s.cost_per_request - 0.006 / 4) < 1e-9


async def test_per_provider_breakdown(trace_store):
    await _write(trace_store, [
        _trace("success", "groq", latency=100.0, cost=0.001),
        _trace("success", "groq", latency=200.0, cost=0.001),
        _trace("success", "ollama", latency=500.0, cost=0.0),
        _trace("success", "groq", depth=1),  # fallback-served
    ])
    s = await Analytics(trace_store.db_path).summary(window_s=10_000)
    names = {p.provider: p for p in s.providers}
    assert names["groq"].served == 3
    assert names["ollama"].served == 1
    assert s.fallback_used == 1


async def test_window_filters_old_traces(trace_store):
    old = _trace("success", "groq")
    old.ts = 0.0  # far in the past
    await _write(trace_store, [old, _trace("success", "groq")])
    s = await Analytics(trace_store.db_path).summary(window_s=3600)
    assert s.total == 1  # the ancient trace is outside the window
