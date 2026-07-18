"""Spend anomaly detection: baseline math, the floor, dedup, and new-key behavior."""

from __future__ import annotations

import uuid

import pytest

from gateway.alerts import Alerter
from gateway.analytics import Analytics
from gateway.config import SpendWatchSettings
from gateway.spendwatch import SpendWatch, _utc_day_start
from gateway.tracing import Trace

NOW = 1_752_800_000.0  # fixed "wall clock" for deterministic day boundaries
DAY_START = _utc_day_start(NOW)


class RecordingAlerter(Alerter):
    def __init__(self):
        self.calls: list[tuple[str, float, float]] = []

    async def spend_anomaly(self, key_name: str, today_usd: float, baseline_usd: float) -> None:
        self.calls.append((key_name, today_usd, baseline_usd))


def _trace(key: str, cost: float, ts: float) -> Trace:
    return Trace(
        id=f"trace-{uuid.uuid4().hex[:24]}",
        model_class="chat-default",
        key_name=key,
        cost_usd=cost,
        latency_ms=10.0,
        ts=ts,
    )


@pytest.fixture
async def watch_parts(trace_store):
    def record(key: str, cost: float, ts: float) -> None:
        trace_store.record(_trace(key, cost, ts))

    async def build(settings: SpendWatchSettings | None = None):
        await trace_store.flush()
        analytics = Analytics(trace_store.db_path)
        alerter = RecordingAlerter()
        watch = SpendWatch(
            analytics,
            alerter,
            settings or SpendWatchSettings(multiplier=3.0, min_usd=0.05, baseline_days=7),
            clock=lambda: NOW,
        )
        return watch, alerter

    return record, build


async def test_runaway_key_alerts_and_steady_key_does_not(watch_parts):
    record, build = watch_parts
    for day in range(1, 8):  # 7 days of history
        record("steady", 0.20, DAY_START - day * 86_400 + 100)
        record("runaway", 0.01, DAY_START - day * 86_400 + 200)
    record("steady", 0.20, NOW - 60)  # today: exactly its usual day
    record("runaway", 1.00, NOW - 60)  # today: 100x its usual day

    watch, alerter = await build()
    assert await watch.check_once() == ["runaway"]
    (key, today, baseline), = alerter.calls
    assert key == "runaway"
    assert today == pytest.approx(1.00)
    assert baseline == pytest.approx(0.01)


async def test_alert_fires_once_per_key_per_day(watch_parts):
    record, build = watch_parts
    record("runaway", 1.00, NOW - 60)
    watch, alerter = await build()
    assert await watch.check_once() == ["runaway"]
    assert await watch.check_once() == []  # deduplicated
    assert len(alerter.calls) == 1


async def test_spend_below_floor_never_alerts(watch_parts):
    record, build = watch_parts
    record("tiny", 0.01, NOW - 60)  # above 3× its (zero) baseline, but under the floor
    watch, alerter = await build()
    assert await watch.check_once() == []
    assert alerter.calls == []


async def test_new_key_alerts_on_first_spend_above_floor(watch_parts):
    record, build = watch_parts
    record("brand-new", 0.10, NOW - 60)  # no history at all
    watch, _ = await build()
    assert await watch.check_once() == ["brand-new"]


async def test_history_outside_baseline_window_is_ignored(watch_parts):
    record, build = watch_parts
    # Heavy spend 30 days ago must not raise the baseline enough to mask today's anomaly.
    record("returning", 50.0, DAY_START - 30 * 86_400)
    record("returning", 1.00, NOW - 60)
    watch, _ = await build()
    assert await watch.check_once() == ["returning"]
