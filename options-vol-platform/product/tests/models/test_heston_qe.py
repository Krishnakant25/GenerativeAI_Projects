import numpy as np
import pytest

from volplatform._accel import HAVE_RUST
from volplatform.models import HestonParams, heston_price, mc_heston_price
from volplatform.models.heston_qe import _simulate

BASE = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
HARSH = HestonParams(0.04, 0.5, 0.04, 1.5, -0.95)
BACKENDS = [
    "python",
    pytest.param("rust", marks=pytest.mark.skipif(not HAVE_RUST, reason="no volcore")),
]


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
def test_qe_agrees_with_fourier_within_three_se(backend):  # spec threshold
    rng = np.random.default_rng(11)
    for K in (80.0, 100.0, 120.0):
        mc = mc_heston_price(100.0, K, 1.0, 0.03, 0.0, BASE, "call", 100, 200_000, rng, backend)
        exact = heston_price(100.0, K, 1.0, 0.03, 0.0, BASE, "call")
        assert abs(mc.price - exact) < 3 * mc.std_error, (K, mc, exact)


@pytest.mark.parametrize("backend", BACKENDS)
def test_qe_variance_never_negative(backend):  # Review Focus 4
    _, vmin = _simulate(100.0, 1.0, 0.03, 0.0, HARSH, 50, 20_000, np.random.default_rng(2), backend)
    assert vmin >= 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_qe_fast_smoke(backend):  # runs in CI
    mc = mc_heston_price(
        100.0, 100.0, 1.0, 0.03, 0.0, BASE, "call", 50, 5_000, np.random.default_rng(4), backend
    )
    exact = heston_price(100.0, 100.0, 1.0, 0.03, 0.0, BASE, "call")
    assert abs(mc.price - exact) < 5 * mc.std_error


@pytest.mark.parametrize("backend", BACKENDS)
def test_qe_forward_is_martingale(backend):
    st, _ = _simulate(100.0, 2.0, 0.04, 0.01, HARSH, 40, 100_000, np.random.default_rng(9), backend)
    fwd = 100.0 * np.exp((0.04 - 0.01) * 2.0)
    se = st.std(ddof=1) / np.sqrt(len(st))
    assert abs(st.mean() - fwd) < 4 * se
