import numpy as np
import pytest

from volplatform.pricing import bs_price


def test_atm_reference_values():
    assert bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call") == pytest.approx(10.450583572, abs=1e-6)
    assert bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "put") == pytest.approx(5.573526022, abs=1e-6)


def test_hull_textbook_example():  # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.2, "call") == pytest.approx(4.7594, abs=1e-4)
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.2, "put") == pytest.approx(0.8086, abs=1e-4)


def test_put_call_parity_with_dividends():
    K = np.linspace(50, 150, 21)
    c = bs_price(100, K, 0.7, 0.03, 0.015, 0.25, "call")
    p = bs_price(100, K, 0.7, 0.03, 0.015, 0.25, "put")
    assert np.allclose(c - p, 100 * np.exp(-0.015 * 0.7) - K * np.exp(-0.03 * 0.7), atol=1e-10)


def test_expiry_returns_intrinsic():  # Review Focus 1
    assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == pytest.approx(5.0)
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == pytest.approx(0.0)
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "put") == pytest.approx(5.0)


def test_zero_vol_is_discounted_forward_intrinsic():
    expected = 100 * np.exp(-0.01) - 90 * np.exp(-0.05)
    assert bs_price(100, 90, 1.0, 0.05, 0.01, 0.0, "call") == pytest.approx(expected)


def test_vectorised_over_strikes_returns_array():
    out = bs_price(100, np.array([90.0, 100.0, 110.0]), 1.0, 0.05, 0.0, 0.2, "call")
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    assert np.all(np.diff(out) < 0)  # calls get cheaper as the strike rises


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bs_price(-1, 100, 1.0, 0.05, 0.0, 0.2, "call")
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "straddle")


def _quantlib_price(S, K, days, r, q, sigma, option_type):
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(15, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    rf = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc, ql.Continuous))
    dv = ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc, ql.Continuous))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc))
    process = ql.BlackScholesMertonProcess(spot, dv, rf, vol)
    kind = ql.Option.Call if option_type == "call" else ql.Option.Put
    opt = ql.EuropeanOption(ql.PlainVanillaPayoff(kind, K), ql.EuropeanExercise(today + days))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return opt.NPV()


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_matches_quantlib(option_type):
    for K in (70.0, 90.0, 100.0, 115.0, 140.0):
        for days in (30, 182, 365, 730):
            for sigma in (0.1, 0.25, 0.6):
                ours = bs_price(100.0, K, days / 365.0, 0.04, 0.015, sigma, option_type)
                ref = _quantlib_price(100.0, K, days, 0.04, 0.015, sigma, option_type)
                assert abs(ours - ref) < 1e-8, (K, days, sigma)
