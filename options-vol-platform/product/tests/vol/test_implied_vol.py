import numpy as np
import pytest

from volplatform.pricing import bs_greeks, bs_price
from volplatform.vol import implied_vol, implied_vol_vec, price_bounds


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_round_trip_over_grid(option_type):
    checked = 0
    for sigma in (0.05, 0.2, 0.5, 1.0):
        for K in (50.0, 80.0, 100.0, 120.0, 150.0):
            for T in (0.05, 0.5, 2.0):
                p = bs_price(100.0, K, T, 0.03, 0.01, sigma, option_type)
                lb, _ = price_bounds(100.0, K, T, 0.03, 0.01, option_type)
                if p - lb < 1e-8:  # no time value -> no information about sigma
                    continue
                iv = implied_vol(p, 100.0, K, T, 0.03, 0.01, option_type)
                # Always: the solved vol reprices the quote.
                repriced = bs_price(100.0, K, T, 0.03, 0.01, iv, option_type)
                assert repriced == pytest.approx(p, abs=1e-9), (sigma, K, T)
                # Where vega is meaningful, sigma itself is recovered. With vega ~ 0 the
                # problem is ill-conditioned: dSigma = dPrice / vega.
                if bs_greeks(100.0, K, T, 0.03, 0.01, sigma, option_type).vega > 1e-3:
                    assert iv == pytest.approx(sigma, abs=1e-6), (sigma, K, T)
                checked += 1
    assert checked > 40


def test_deep_otm_low_vega_uses_fallback():  # Review Focus 2
    p = bs_price(100, 250, 0.1, 0.02, 0.0, 0.6, "call")
    assert implied_vol(p, 100, 250, 0.1, 0.02, 0.0, "call") == pytest.approx(0.6, abs=1e-5)


def test_below_intrinsic_returns_nan():  # Review Focus 3
    assert np.isnan(implied_vol(4.0, 105, 100, 0.5, 0.0, 0.0, "call"))


def test_above_upper_bound_returns_nan():  # Review Focus 3
    assert np.isnan(implied_vol(101.0, 100, 100, 0.5, 0.0, 0.0, "call"))


def test_expiry_returns_nan():  # Review Focus 1
    assert np.isnan(implied_vol(5.0, 105, 100, 0.0, 0.0, 0.0, "call"))


def test_vectorised_matches_scalar_and_keeps_shape():
    K = np.array([[80.0, 100.0], [120.0, 140.0]])
    p = bs_price(100.0, K, 0.75, 0.02, 0.0, 0.3, "put")
    out = implied_vol_vec(p, 100.0, K, 0.75, 0.02, 0.0, "put")
    assert out.shape == (2, 2)
    assert np.allclose(out, 0.3, atol=1e-7)


def test_unresolvable_time_value_is_nan():
    # Found by the P8 surrogate benchmark: a 2.5e-14 price "converged" at the starting guess
    # (0.025) because the absolute tolerance exceeded the price itself.
    assert np.isnan(implied_vol(2.5e-14, 1.0, 1.07, 0.05, 0.0, 0.0, "call"))
    assert np.isnan(implied_vol_vec(np.array([2.5e-14]), 1.0, 1.07, 0.05, 0.0, 0.0, "call"))[0]
