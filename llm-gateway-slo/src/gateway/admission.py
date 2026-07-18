"""Priority admission + load shedding (ARCHITECTURE.md step ②).

The scarce resource is provider concurrency: a fixed number of dispatch slots shared by all
requests. When every slot is busy, arriving requests wait in per-class queues and are woken
strictly by priority (``interactive`` > ``standard`` > ``batch``). Each class has a queue cap
— batch's is smallest (0 by default: shed immediately when saturated) — so under sustained
overload the lowest classes shed first, with ``429 + Retry-After``, long before interactive
traffic queues meaningfully.

Admission gates the *provider dispatch* section of the request path only: policy checks and
cache lookups are cheap and local, so cache hits never consume a slot. Shed requests are
traced with ``outcome="shed"`` — reported separately from both availability (the SLO measures
provider reliability, and shedding is the explicit backpressure contract that protects it)
and client errors (shedding is the gateway's choice, not the caller's fault).

Single event loop, so no locks; correctness relies on never awaiting between checking and
mutating slot state.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque

PRIORITIES = ("interactive", "standard", "batch")


class ShedError(Exception):
    """The request was shed: all slots busy and its class's queue is full."""

    def __init__(self, priority: str, retry_after_s: float):
        super().__init__(f"overloaded: '{priority}' queue full")
        self.priority = priority
        self.retry_after_s = retry_after_s


class AdmissionController:
    def __init__(
        self,
        max_concurrent: int,
        queue_limits: dict[str, int] | None = None,
        retry_after_s: float = 1.0,
    ):
        limits = queue_limits or {}
        self._slots_free = max_concurrent
        self._queue_limits = {p: limits.get(p, 0) for p in PRIORITIES}
        self._retry_after_s = retry_after_s
        self._waiters: dict[str, deque[asyncio.Future]] = {p: deque() for p in PRIORITIES}

    def queued(self) -> dict[str, int]:
        """Live queue depth per class (for /metrics and tests)."""
        return {p: len(q) for p, q in self._waiters.items()}

    async def acquire(self, priority: str = "standard") -> None:
        """Take a dispatch slot, waiting in the class queue if saturated.

        Raises :class:`ShedError` immediately when the class's queue is at its cap."""
        if priority not in self._waiters:
            priority = "standard"
        if self._slots_free > 0:
            self._slots_free -= 1
            return

        queue = self._waiters[priority]
        if len(queue) >= self._queue_limits[priority]:
            raise ShedError(priority, self._retry_after_s)

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        queue.append(fut)
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # The slot was granted in the same tick we were cancelled — pass it on
                # so it isn't leaked.
                self.release()
            else:
                with contextlib.suppress(ValueError):
                    queue.remove(fut)
            raise

    def release(self) -> None:
        """Hand the freed slot to the highest-priority waiter, or return it to the pool."""
        for priority in PRIORITIES:
            queue = self._waiters[priority]
            while queue:
                fut = queue.popleft()
                if not fut.done():
                    fut.set_result(None)
                    return
        self._slots_free += 1
