"""Token-bucket rate limiting per key (ARCHITECTURE.md step ②).

A bucket holds up to ``burst`` tokens and refills at ``rate_per_sec``. Each request takes one
token; an empty bucket means "too many requests" (429). This is burst protection, orthogonal to
budgets — it caps *rate*, not cumulative spend — so it is in-memory only (nothing to persist).

Time is injected for deterministic tests. Buckets are created per key on first use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from gateway.config import RateLimitSettings


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, key_name: str, settings: RateLimitSettings) -> bool:
        """Take one token if available. Returns False when the bucket is empty."""
        now = self._clock()
        bucket = self._buckets.get(key_name)
        if bucket is None:
            bucket = _Bucket(tokens=float(settings.burst), last_refill=now)
            self._buckets[key_name] = bucket

        elapsed = now - bucket.last_refill
        bucket.tokens = min(settings.burst, bucket.tokens + elapsed * settings.rate_per_sec)
        bucket.last_refill = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True
        return False
