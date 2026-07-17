"""Retry policy: bounded retries with jittered exponential backoff.

Applies to *transient* faults on a single provider (timeouts, 5xx/connection errors)
before the request falls over to the next provider in the chain. Rate limits and bad
requests are not retried on the same provider — the first trips the breaker, the second
is a client error.

Backoff is full-jittered (``random_uniform(0, base * 2**attempt)``, capped) to avoid
synchronized retry storms against a recovering provider. Kept deliberately small so a
provider failure still meets the < 2s failover SLO.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 2  # total tries per provider (1 = no retry)
    base_delay_s: float = 0.1
    max_delay_s: float = 1.0

    def backoff(self, attempt: int, rng: random.Random | None = None) -> float:
        """Delay before retry ``attempt`` (0-indexed: the wait after the 1st failure).
        Full jitter over the capped exponential window."""
        rng = rng or random
        window = min(self.max_delay_s, self.base_delay_s * (2**attempt))
        return rng.uniform(0, window)
