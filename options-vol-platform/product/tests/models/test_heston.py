import numpy as np
import pytest

from volplatform.models import HestonParams, heston_price
from volplatform.pricing import bs_price
from volplatform.vol import implied_vol

BASE = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)


def _quantlib_heston(S, K, days, r, q, p: HestonParams):
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(15, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    rf = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc, ql.Continuous))
    dv = ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc, ql.Continuous))
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    process = ql.HestonProcess(rf, dv, spot, p.v0, p.kappa, p.theta, p.xi, p.rho)
    engine = ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-12, 100_000)
    opt = ql.EuropeanOption(
        ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(today + days)
    )
    opt.setPricingEngine(engine)
    return opt.NPV()


def test_matches_quantlib_analytic_heston():
    for days in (91, 365, 730):
        for K in (70.0, 85.0, 100.0, 115.0, 130.0):
            ours = heston_price(100.0, K, days / 365.0, 0.03, 0.01, BASE, "call")
            ref = _quantlib_heston(100.0, K, days, 0.03, 0.01, BASE)
            assert ours == pytest.approx(ref, abs=1e-6), (days, K)


def test_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=0.0)
    assert heston_price(100, 100, 1.0, 0.05, 0.0, p, "call") == pytest.approx(
        bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call"), abs=1e-4
    )


def test_put_call_parity():
    K = np.array([80.0, 100.0, 120.0])
    c = heston_price(100, K, 0.8, 0.04, 0.02, BASE, "call")
    p = heston_price(100, K, 0.8, 0.04, 0.02, BASE, "put")
    assert np.allclose(c - p, 100 * np.exp(-0.02 * 0.8) - K * np.exp(-0.04 * 0.8), atol=1e-8)


def test_negative_rho_produces_downward_skew():
    ivs = [
        implied_vol(
            heston_price(100, K, 1.0, 0.03, 0.0, BASE, "call"), 100, K, 1.0, 0.03, 0, "call"
        )
        for K in (80.0, 100.0, 120.0)
    ]
    assert ivs[0] > ivs[1] > ivs[2]


def test_feller():
    assert BASE.feller_ok() is False  # 2*2*0.04 = 0.16 < 0.25: realistic equity params violate it
    assert HestonParams(0.04, 3.0, 0.04, 0.3, -0.5).feller_ok() is True


@pytest.mark.parametrize(
    "params",
    [  # Review Focus 4
        HestonParams(0.04, 0.5, 0.04, 1.5, -0.95),  # Feller violated, strong skew
        HestonParams(0.09, 5.0, 0.02, 0.9, 0.95),  # rho near +1
    ],
)
def test_harsh_parameters_stay_finite(params):
    K = np.linspace(50, 150, 11)
    T = 5.0
    c = heston_price(100.0, K, T, 0.03, 0.0, params, "call")
    assert np.all(np.isfinite(c))
    assert np.all(c >= np.maximum(100 - K * np.exp(-0.03 * T), 0) - 1e-10)
    assert np.all(c <= 100 + 1e-10)
