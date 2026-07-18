"""Spend forecasting + anomaly alerts (ARCHITECTURE.md control plane).

Catches the runaway-loop client: a key whose spend today diverges from its own history.
Each check compares every key's UTC-today spend against ``multiplier`` × its trailing
``baseline_days`` daily average, with a ``min_usd`` floor below which nothing ever alerts.
A key with no history alerts on any spend above the floor — a key that historically spends
nothing suddenly spending *is* the anomaly.

Reads go through :class:`~gateway.analytics.Analytics` (separate read connection, WAL), so
the watcher never touches the request path. Alerts are deduplicated per key per UTC day.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import UTC, datetime

from gateway.alerts import Alerter
from gateway.analytics import Analytics
from gateway.config import SpendWatchSettings

logger = logging.getLogger("gateway.spendwatch")


def _utc_day_start(ts: float) -> float:
    day = datetime.fromtimestamp(ts, tz=UTC).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return day.timestamp()


class SpendWatch:
    def __init__(
        self,
        analytics: Analytics,
        alerter: Alerter,
        settings: SpendWatchSettings,
        clock=time.time,
    ):
        self._analytics = analytics
        self._alerter = alerter
        self._settings = settings
        self._clock = clock
        self._alerted: set[tuple[str, str]] = set()  # (key_name, utc-date) already alerted
        self._task: asyncio.Task | None = None

    async def check_once(self) -> list[str]:
        """Run one anomaly sweep. Returns the keys alerted on (for tests/ops)."""
        now = self._clock()
        day_start = _utc_day_start(now)
        date_label = datetime.fromtimestamp(day_start, tz=UTC).date().isoformat()
        baseline_start = day_start - self._settings.baseline_days * 86_400.0

        today = await self._analytics.spend_by_key(day_start, now)
        history = await self._analytics.spend_by_key(baseline_start, day_start)

        alerted: list[str] = []
        for key_name, spend in sorted(today.items()):
            if spend < self._settings.min_usd:
                continue
            baseline_daily = history.get(key_name, 0.0) / self._settings.baseline_days
            threshold = max(self._settings.min_usd, self._settings.multiplier * baseline_daily)
            if spend >= threshold and (key_name, date_label) not in self._alerted:
                self._alerted.add((key_name, date_label))
                await self._alerter.spend_anomaly(key_name, spend, baseline_daily)
                alerted.append(key_name)
        return alerted

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while True:
            try:
                await self.check_once()
            except Exception:  # the watcher must survive transient read errors
                logger.exception("spend check failed; will retry next interval")
            await asyncio.sleep(self._settings.interval_s)
