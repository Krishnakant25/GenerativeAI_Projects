"""Prometheus text-format exposition (ARCHITECTURE.md control plane).

Hand-rendered rather than pulling in ``prometheus_client`` — the metric set is small and the
gateway values dependency thrift. Metrics are computed from the trace :class:`~gateway.analytics.
Summary` plus live circuit-breaker state, so ``/metrics`` reflects the same numbers as the status
page. Snapshot gauges over the SLO window; a Prometheus server scraping this still gets a useful
time series.
"""

from __future__ import annotations

from gateway.analytics import Summary
from gateway.reliability.breaker import CircuitBreaker

_BREAKER_STATE_CODE = {"closed": 0, "half_open": 1, "open": 2}


def render(summary: Summary, breakers: dict[str, CircuitBreaker]) -> str:
    lines: list[str] = []

    def metric(name: str, value: float, help_text: str, mtype: str = "gauge", labels: str = ""):
        if not any(line.startswith(f"# TYPE {name} ") for line in lines):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
        suffix = f"{{{labels}}}" if labels else ""
        lines.append(f"{name}{suffix} {value}")

    metric("gateway_requests_total", summary.total, "All requests seen in the window.", "counter")
    metric("gateway_success_total", summary.success, "Successful responses.", "counter")
    metric(
        "gateway_provider_error_total",
        summary.provider_error,
        "Requests that failed after exhausting the provider chain.",
        "counter",
    )
    metric(
        "gateway_client_error_total",
        summary.client_error,
        "Requests rejected by policy (budget, rate limit, PII, bad request).",
        "counter",
    )
    metric(
        "gateway_shed_total",
        summary.shed,
        "Requests shed under overload (429 + Retry-After); excluded from availability.",
        "counter",
    )
    metric("gateway_availability_ratio", round(summary.availability, 5),
           "success / (success + provider_error).")
    metric("gateway_latency_ms", round(summary.latency_p50_ms, 2),
           "Response latency quantiles (ms).", labels='quantile="0.5"')
    metric("gateway_latency_ms", round(summary.latency_p95_ms, 2),
           "Response latency quantiles (ms).", labels='quantile="0.95"')
    metric("gateway_latency_ms", round(summary.latency_p99_ms, 2),
           "Response latency quantiles (ms).", labels='quantile="0.99"')
    metric("gateway_cache_hit_ratio", round(summary.cache_hit_ratio, 5),
           "Cache hits / successful responses.")
    metric("gateway_tokens_saved_total", summary.tokens_saved,
           "Tokens saved by cache hits.", "counter")
    metric("gateway_cost_usd_total", round(summary.cost_usd_total, 6),
           "Total provider cost in the window.", "counter")
    metric("gateway_fallback_used_total", summary.fallback_used,
           "Successful responses served by a fallback provider.", "counter")

    for p in summary.providers:
        metric("gateway_provider_served_total", p.served,
               "Requests served per provider.", "counter", labels=f'provider="{p.provider}"')
        metric("gateway_provider_latency_p95_ms", round(p.latency_p95_ms, 2),
               "Per-provider p95 latency (ms).", labels=f'provider="{p.provider}"')

    for name, breaker in sorted(breakers.items()):
        metric("gateway_breaker_state", _BREAKER_STATE_CODE.get(breaker.state.value, 0),
               "Circuit breaker state (0=closed,1=half_open,2=open).",
               labels=f'provider="{name}"')

    return "\n".join(lines) + "\n"
