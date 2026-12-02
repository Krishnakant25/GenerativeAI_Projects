import numpy as np
import pytest
from scipy.stats import norm

from volplatform.pricing import bs_greeks, bs_price
from volplatform.risk import (
    Book,
    Market,
    Position,
    attribute_pnl,
    flat_vol,
    greeks_table,
    historical_var,
    scenario_grid,
)

MKT = Market(spot=100.0, r=0.03, q=0.01, vol=flat_vol(0.2))
BOOK = Book([
    Position("call", 10, 100, 0.25, "short-dated ATM call"),
    Position("put", -5, 90, 0.5, "short OTM put"),
    Position("call", -3, 120, 1.0, "short OTM call"),
    Position("stock", -4),
])  # fmt: skip


def smile(k, T):  # a skewed surface: higher vol for low strikes
    return 0.2 - 0.3 * k + 0.5 * k**2


def test_book_value_is_sum_of_legs_and_matches_black_scholes():
    leg = BOOK.leg_values(MKT)
    assert leg[0] == pytest.approx(10 * bs_price(100, 100, 0.25, 0.03, 0.01, 0.2, "call"))
    assert leg[3] == pytest.approx(-400.0)
    assert BOOK.value(MKT) == pytest.approx(leg.sum())


def test_total_greeks_equal_sum_of_legs():
    t = greeks_table(BOOK, MKT)
    legs, total = t.iloc[:-1], t.iloc[-1]
    for g in ("delta", "gamma", "vega", "theta", "rho"):
        assert total[g] == pytest.approx(legs[g].sum())
    one = bs_greeks(100, 90, 0.5, 0.03, 0.01, 0.2, "put")
    assert t.loc[1, "vega"] == pytest.approx(-5 * one.vega)
    assert t.loc[3, "delta"] == -4


def test_book_delta_matches_bump_and_revalue():
    m = Market(100.0, 0.03, 0.01, smile)
    h = 1e-3
    fd = (BOOK.value(m.bumped(np.log1p(h / 100))) - BOOK.value(m.bumped(np.log1p(-h / 100)))) / (
        2 * h
    )
    assert greeks_table(BOOK, m).iloc[-1]["delta"] == pytest.approx(fd, rel=1e-6)


def test_scenario_grid_zero_at_origin_and_monotone_for_long_call():
    grid = scenario_grid(BOOK, MKT)
    assert grid.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-12)
    long_call = Book([Position("call", 1, 100, 0.5)])
    g = scenario_grid(long_call, MKT)
    assert (np.diff(g[0.0].to_numpy()) > 0).all()  # more spot, more value
    assert (np.diff(g.loc[0.0].to_numpy()) > 0).all()  # more vol, more value


def test_var_of_linear_position_matches_normal_formula():
    stock = Book([Position("stock", 100)])
    rets = np.random.default_rng(0).normal(0, 0.01, 200_000)
    res = historical_var(stock, MKT, rets, level=0.99, horizon=0.0)
    # P&L = 100 * 100 * (e^r - 1) ~ 10000 * r; 99% VaR ~ 10000 * 0.01 * 2.326
    assert res.var == pytest.approx(10_000 * 0.01 * norm.ppf(0.99), rel=0.02)
    assert res.es > res.var


def test_attribution_reconciles_exactly_and_explains_small_moves():
    m1 = MKT.bumped(spot_ret=0.002, vol_shift=0.001, dt=1 / 365)
    a = attribute_pnl(BOOK, MKT, m1)
    parts = a["delta"] + a["gamma"] + a["vega"] + a["theta"] + a["unexplained"]
    assert parts == pytest.approx(a["actual"], abs=1e-12)
    assert abs(a["unexplained"]) < 0.02 * abs(a["actual"])


def test_attribution_residual_grows_for_large_moves():
    small = attribute_pnl(BOOK, MKT, MKT.bumped(spot_ret=0.002))
    large = attribute_pnl(BOOK, MKT, MKT.bumped(spot_ret=0.1))
    assert abs(large["unexplained"]) > 50 * abs(small["unexplained"])  # third-order term


def test_sticky_strike_vol_does_not_move_with_spot():
    m = Market(100.0, 0.0, 0.0, smile)
    assert m.bumped(0.1).leg_vol(90, 0.5) == pytest.approx(m.leg_vol(90, 0.5))


def test_expired_option_is_worth_intrinsic():
    b = Book([Position("call", 1, 95, 0.1)])
    assert b.value(MKT.bumped(dt=0.2)) == pytest.approx(5.0)
