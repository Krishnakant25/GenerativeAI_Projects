import numpy as np
import pytest

from volplatform.pricing import bs_greeks, fd_greeks


def test_atm_closed_form_greeks():
    g = bs_greeks(100, 100, 1.0, 0.05, 0.0, 0.2, "call")
    assert g.delta == pytest.approx(0.636831, abs=1e-6)
    assert g.gamma == pytest.approx(0.018762, abs=1e-6)
    assert g.vega == pytest.approx(37.5240, abs=1e-4)
    assert g.theta == pytest.approx(-6.414028, abs=1e-5)
    assert g.rho == pytest.approx(53.232482, abs=1e-5)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_closed_form_matches_finite_differences(option_type):
    K, T, sig = np.meshgrid([80.0, 100.0, 125.0], [0.1, 0.5, 2.0], [0.15, 0.4], indexing="ij")
    K, T, sig = K.ravel(), T.ravel(), sig.ravel()
    cf = bs_greeks(100.0, K, T, 0.03, 0.01, sig, option_type)
    fd = fd_greeks(100.0, K, T, 0.03, 0.01, sig, option_type)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        a, b = getattr(cf, name), getattr(fd, name)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-6), name


def test_put_call_delta_relation():
    c = bs_greeks(100, 95, 0.5, 0.03, 0.02, 0.3, "call")
    p = bs_greeks(100, 95, 0.5, 0.03, 0.02, 0.3, "put")
    assert c.delta - p.delta == pytest.approx(np.exp(-0.02 * 0.5))
    assert c.gamma == pytest.approx(p.gamma)
    assert c.vega == pytest.approx(p.vega)


def test_greeks_finite_at_expiry():  # Review Focus 1
    g = bs_greeks(100, 100, 0.0, 0.05, 0.0, 0.2, "call")
    assert all(np.isfinite(v) for v in (g.delta, g.gamma, g.vega, g.theta, g.rho))
    assert g.delta == 0.5
    assert bs_greeks(110, 100, 0.0, 0.05, 0.0, 0.2, "put").delta == 0.0
    assert bs_greeks(90, 100, 0.0, 0.05, 0.0, 0.2, "put").delta == -1.0
