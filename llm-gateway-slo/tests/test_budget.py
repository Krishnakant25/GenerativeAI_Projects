"""Budget ledger: caps, settlement, persistence, 80% warnings, and the core property —
no interleaving of concurrent requests can overspend the request budget."""

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gateway.budget import BudgetExceeded, BudgetLedger
from gateway.config import BudgetSettings

FIXED_T = 1_700_000_000.0  # fixed clock → stable day/month period keys


def _ledger(path, t=FIXED_T):
    return BudgetLedger(str(path), clock=lambda: t)


async def _admit_n(ledger, key, budget, n):
    ok = 0
    for _ in range(n):
        try:
            await ledger.admit(key, budget)
            ok += 1
        except BudgetExceeded:
            pass
    return ok


async def test_requests_per_day_cap(tmp_path):
    ledger = _ledger(tmp_path / "b.db")
    await ledger.start()
    budget = BudgetSettings(requests_per_day=3)
    assert await _admit_n(ledger, "k", budget, 5) == 3
    await ledger.stop()


async def test_tokens_and_cost_gate_after_settle(tmp_path):
    ledger = _ledger(tmp_path / "b.db")
    await ledger.start()
    budget = BudgetSettings(tokens_per_day=100, usd_per_month=1.0)

    res = await ledger.admit("k", budget)
    await ledger.settle(res, tokens=100, cost_usd=0.5, budget=budget)  # hits token cap
    with pytest.raises(BudgetExceeded) as exc:
        await ledger.admit("k", budget)
    assert exc.value.dimension == "tokens_per_day"
    await ledger.stop()


async def test_cost_per_month_cap(tmp_path):
    ledger = _ledger(tmp_path / "b.db")
    await ledger.start()
    budget = BudgetSettings(usd_per_month=1.0)
    res = await ledger.admit("k", budget)
    await ledger.settle(res, tokens=10, cost_usd=1.0, budget=budget)
    with pytest.raises(BudgetExceeded) as exc:
        await ledger.admit("k", budget)
    assert exc.value.dimension == "usd_per_month"
    await ledger.stop()


async def test_counters_survive_restart(tmp_path):
    path = tmp_path / "b.db"
    budget = BudgetSettings(requests_per_day=10)
    ledger = _ledger(path)
    await ledger.start()
    res = await ledger.admit("k", budget)
    await ledger.settle(res, tokens=42, cost_usd=0.25, budget=budget)
    await ledger.stop()

    reopened = _ledger(path)
    await reopened.start()
    snap = await reopened.snapshot("k")
    assert snap == {"requests_today": 1, "tokens_today": 42, "cost_this_month": 0.25}
    await reopened.stop()


async def test_settle_reports_80pct_crossing(tmp_path):
    ledger = _ledger(tmp_path / "b.db")
    await ledger.start()
    budget = BudgetSettings(tokens_per_day=100)
    res = await ledger.admit("k", budget)
    warned = await ledger.settle(res, tokens=85, cost_usd=0.0, budget=budget)  # crosses 80
    assert "tokens_per_day" in warned
    # A second settle that stays above 80% must not re-warn.
    res2 = await ledger.admit("k", budget)
    warned2 = await ledger.settle(res2, tokens=1, cost_usd=0.0, budget=budget)
    assert warned2 == []
    await ledger.stop()


@settings(deadline=None, max_examples=60)
@given(cap=st.integers(min_value=1, max_value=40), n=st.integers(min_value=0, max_value=80))
def test_no_interleaving_overspends_request_budget(cap, n):
    """Property: with a per-day request cap of `cap`, firing `n` concurrent admits admits
    exactly min(n, cap) — never one more. This is what a race in check-then-increment would
    break, so it's the guarantee we most need to hold."""

    async def run():
        ledger = BudgetLedger(":memory:", clock=lambda: FIXED_T)
        await ledger.start()
        budget = BudgetSettings(requests_per_day=cap)

        async def one():
            try:
                await ledger.admit("k", budget)
                return 1
            except BudgetExceeded:
                return 0

        admitted = sum(await asyncio.gather(*(one() for _ in range(n))))
        await ledger.stop()
        return admitted

    assert asyncio.run(run()) == min(n, cap)
