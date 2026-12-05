import numpy as np
import pytest

from volplatform.data.chain import build_chain
from volplatform.data.synthetic import synthetic_snapshot
from volplatform.models import HestonParams
from volplatform.pricing import bs_price
from volplatform.surface import (
    Expiry,
    SSVIParams,
    SVIParams,
    check_static_arbitrage,
    clean_quotes,
    durrleman_g,
    fit_surface,
    fit_svi,
)

K_GRID = np.linspace(-1.5, 1.5, 601)
HESTON = HestonParams(v0=0.03, kappa=2.5, theta=0.045, xi=0.6, rho=-0.7)


def test_svi_fit_recovers_known_slice():
    true = SVIParams(a=0.02, b=0.12, rho=-0.5, m=0.05, sig=0.15)
    k = np.linspace(-0.6, 0.4, 30)
    got = fit_svi(k, true.w(k))
    assert np.max(np.abs(got.w(k) - true.w(k))) < 1e-6  # optimiser tolerance; ~1e-5 in vol


def test_vogt_example_has_butterfly_arbitrage():
    # Axel Vogt's classic SVI slice (T = 1): valid parameters, yet a negative density.
    vogt = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sig=0.4153)
    assert durrleman_g(vogt, K_GRID).min() < 0


def test_reasonable_slice_has_no_butterfly_arbitrage():
    assert durrleman_g(SVIParams(0.02, 0.12, -0.5, 0.05, 0.15), K_GRID).min() > 0


def test_ssvi_inside_bounds_is_arbitrage_free():
    p = SSVIParams(rho=-0.6, eta=1.2, gamma=0.4)
    assert p.no_butterfly_condition()
    thetas = [0.01, 0.02, 0.04, 0.08]
    for th in thetas:  # butterfly: express each slice as SVI-like via finite differences of g
        w = p.w(K_GRID, th)
        w1, w2 = np.gradient(w, K_GRID), np.gradient(np.gradient(w, K_GRID), K_GRID)
        g = (1 - K_GRID * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2
        assert g[5:-5].min() > -1e-6
    for a, b in zip(thetas, thetas[1:], strict=False):  # calendar
        assert np.all(p.w(K_GRID, b) >= p.w(K_GRID, a))


@pytest.fixture(scope="module")
def heston_chain():
    chain, _ = build_chain(synthetic_snapshot(HESTON, noise=0.002, seed=1))
    return chain


def test_cleaning_removes_injected_outliers():
    good, _ = build_chain(synthetic_snapshot(HESTON, seed=3))
    chain, _ = build_chain(synthetic_snapshot(HESTON, bad_quotes=12, seed=3))
    key = ["T", "strike", "option_type"]

    def corrupted(c):
        m = c.merge(good[[*key, "iv"]], on=key, suffixes=("", "_true"))
        return int(((m["iv"] - m["iv_true"]).abs() > 0.002).sum())

    assert corrupted(chain) >= 3  # some bad quotes reach the OTM chain
    clean, rep = clean_quotes(chain)
    assert corrupted(clean) == 0  # ...and none survive cleaning
    assert rep.n_out > 0.9 * rep.n_in  # good quotes do


def test_surface_fits_heston_and_is_arbitrage_free(heston_chain):
    fit = fit_surface(heston_chain)
    assert max(fit.slice_rmse.values()) < 0.3  # vol points
    assert fit.ssvi_rmse < 1.0  # three numbers for the whole surface
    assert fit.ssvi.no_butterfly_condition()
    # The SSVI surface, converted back to prices, passes the price-based static checks too.
    S, r = 5000.0, 0.04
    exps = []
    for T in sorted(fit.theta):
        F = float(heston_chain.loc[np.isclose(heston_chain["T"], T), "fwd"].iloc[0])
        ks = np.linspace(-0.3, 0.2, 26)
        iv = fit.iv(ks, T)
        df = np.exp(-r * T)
        q = r - np.log(F / S) / T
        calls = bs_price(S, F * np.exp(ks), T, r, q, iv, "call")
        exps.append(Expiry(T, df, F, F * np.exp(ks), np.asarray(calls)))
    assert check_static_arbitrage(exps, tol=1e-6) == []


def test_surface_is_flat_in_vol_outside_the_fitted_maturities(heston_chain):
    """Regression: theta was clamped while T was not, so ATM vol hit 491% near expiry."""
    fit = fit_surface(heston_chain)
    lo, hi = min(fit.theta), max(fit.theta)
    for k in (-0.1, 0.0, 0.05):
        for T in (1e-6, lo / 3):
            assert float(fit.iv(k, T)) == pytest.approx(float(fit.iv(k, lo)))
        assert float(fit.iv(k, 3 * hi)) == pytest.approx(float(fit.iv(k, hi)))
