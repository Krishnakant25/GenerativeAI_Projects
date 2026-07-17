"""Per-provider circuit breaker — a small, explicit state machine.

States (ARCHITECTURE.md step ⑤):

    CLOSED     — calls flow; failures inside a sliding window are counted.
    OPEN       — calls are refused (fail fast) until a cooldown elapses.
    HALF_OPEN  — a single probe call is allowed; success closes, failure re-opens.

The breaker also absorbs provider **rate limiting**: a 429 with a ``Retry-After`` trips
the breaker OPEN until that time via :meth:`throttle_until`, so we skip a throttled
provider instead of burning a request to rediscover it's throttled.

Time is injected (``clock``) so the state machine is deterministically testable without
sleeping. One breaker instance per provider, held for the process lifetime.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        fail_threshold: int = 5,
        window_s: float = 30.0,
        cooldown_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if fail_threshold < 1:
            raise ValueError("fail_threshold must be >= 1")
        self._fail_threshold = fail_threshold
        self._window_s = window_s
        self._cooldown_s = cooldown_s
        self._clock = clock

        self._state = BreakerState.CLOSED
        self._failures: deque[float] = deque()
        self._open_until: float = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        # Reads reflect elapsed time: an OPEN breaker whose cooldown passed is HALF_OPEN.
        self._maybe_reopen_to_half()
        return self._state

    def allow(self) -> bool:
        """Whether a call may proceed right now. Advances OPEN→HALF_OPEN when the
        cooldown has elapsed, and admits exactly one probe while HALF_OPEN."""
        self._maybe_reopen_to_half()
        if self._state == BreakerState.CLOSED:
            return True
        if self._state == BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def on_success(self) -> None:
        self._failures.clear()
        self._probe_in_flight = False
        self._state = BreakerState.CLOSED

    def on_failure(self) -> None:
        now = self._clock()
        if self._state == BreakerState.HALF_OPEN:
            # Probe failed — back to OPEN for another cooldown.
            self._trip(now + self._cooldown_s)
            return
        self._failures.append(now)
        self._prune(now)
        if len(self._failures) >= self._fail_threshold:
            self._trip(now + self._cooldown_s)

    def throttle_until(self, monotonic_deadline: float) -> None:
        """Force OPEN until ``monotonic_deadline`` (provider-signalled rate limit).
        Uses the same OPEN mechanism so ``allow`` skips the provider until then."""
        self._trip(max(self._open_until, monotonic_deadline))

    # -- internals ---------------------------------------------------------

    def _trip(self, open_until: float) -> None:
        self._state = BreakerState.OPEN
        self._open_until = open_until
        self._probe_in_flight = False
        self._failures.clear()

    def _maybe_reopen_to_half(self) -> None:
        if self._state == BreakerState.OPEN and self._clock() >= self._open_until:
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = False

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_s
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()
