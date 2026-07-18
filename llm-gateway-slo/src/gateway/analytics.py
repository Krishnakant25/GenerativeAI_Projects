"""Read-side analytics over the trace store (ARCHITECTURE.md control plane).

Aggregates the structured traces written by the request path into the numbers the status page and
``/metrics`` publish: availability, latency quantiles, cache hit rate, cost, and per-provider
breakdowns over a time window. Reads open a *separate* connection to the trace DB (SQLite WAL
allows concurrent readers), so observability never contends with the write path.

Availability counts ``success`` over ``success + provider_error``; ``client_error`` traces
(budget, rate-limit, PII-block, bad request) are the caller's fault and excluded — the SLO is
about the gateway's reliability, not the caller's mistakes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import aiosqlite


@dataclass
class ProviderStat:
    provider: str
    served: int = 0
    latency_p95_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass
class Summary:
    window_s: float
    total: int = 0
    success: int = 0
    provider_error: int = 0
    client_error: int = 0
    shed: int = 0
    availability: float = 1.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    cache_hits: int = 0
    cache_hit_ratio: float = 0.0
    tokens_saved: int = 0
    cost_usd_total: float = 0.0
    cost_per_request: float = 0.0
    fallback_used: int = 0
    providers: list[ProviderStat] = field(default_factory=list)

    @property
    def valid_requests(self) -> int:
        """Requests that count toward the availability SLO."""
        return self.success + self.provider_error


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


class Analytics:
    def __init__(self, db_path: str, clock=time.time):
        self._db_path = db_path
        self._clock = clock

    async def summary(self, window_s: float) -> Summary:
        cutoff = self._clock() - window_s
        rows = await self._rows_since(cutoff)
        return self._summarize(rows, window_s)

    async def spend_by_key(self, start_ts: float, end_ts: float) -> dict[str, float]:
        """Total provider cost per key over ``[start_ts, end_ts)`` — feeds the spend watcher."""
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            "SELECT key_name, COALESCE(SUM(cost_usd), 0.0) FROM traces "
            "WHERE ts >= ? AND ts < ? AND key_name IS NOT NULL GROUP BY key_name",
            (start_ts, end_ts),
        ) as cur:
            return {row[0]: row[1] async for row in cur}

    async def recent(self, limit: int = 20) -> list[dict]:
        """Most recent traces for the admin traffic tail."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT ts, key_name, model_class, provider_used, cache_status, "
                "fallback_depth, cost_usd, latency_ms, outcome FROM traces "
                "ORDER BY ts DESC LIMIT ?",
                (limit,),
            ) as cur:
                return [dict(r) async for r in cur]

    async def _rows_since(self, cutoff: float) -> list[dict]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT provider_used, cache_status, tokens_saved, cost_usd, latency_ms, "
                "fallback_depth, outcome FROM traces WHERE ts >= ?",
                (cutoff,),
            ) as cur:
                return [dict(r) async for r in cur]

    def _summarize(self, rows: list[dict], window_s: float) -> Summary:
        s = Summary(window_s=window_s, total=len(rows))
        success_latencies: list[float] = []
        per_provider: dict[str, dict] = {}

        for r in rows:
            outcome = r["outcome"]
            if outcome == "success":
                s.success += 1
                success_latencies.append(r["latency_ms"])
            elif outcome == "client_error":
                s.client_error += 1
            elif outcome == "shed":
                # Load shedding is the gateway's backpressure contract (429 + Retry-After),
                # not a provider failure — excluded from availability but reported.
                s.shed += 1
            else:
                s.provider_error += 1

            if str(r["cache_status"]).endswith("_hit"):
                s.cache_hits += 1
            s.tokens_saved += r["tokens_saved"] or 0
            s.cost_usd_total += r["cost_usd"] or 0.0
            if (r["fallback_depth"] or 0) > 0 and outcome == "success":
                s.fallback_used += 1

            provider = r["provider_used"]
            if outcome == "success" and provider:
                p = per_provider.setdefault(provider, {"served": 0, "lat": [], "cost": 0.0})
                p["served"] += 1
                p["lat"].append(r["latency_ms"])
                p["cost"] += r["cost_usd"] or 0.0

        s.availability = s.success / s.valid_requests if s.valid_requests else 1.0
        success_latencies.sort()
        s.latency_p50_ms = _quantile(success_latencies, 0.50)
        s.latency_p95_ms = _quantile(success_latencies, 0.95)
        s.latency_p99_ms = _quantile(success_latencies, 0.99)
        s.cache_hit_ratio = s.cache_hits / s.success if s.success else 0.0
        s.cost_per_request = s.cost_usd_total / s.success if s.success else 0.0

        for provider, p in sorted(per_provider.items()):
            lat = sorted(p["lat"])
            s.providers.append(
                ProviderStat(
                    provider=provider,
                    served=p["served"],
                    latency_p95_ms=_quantile(lat, 0.95),
                    cost_usd=p["cost"],
                )
            )
        return s
