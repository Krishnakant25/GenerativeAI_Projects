import numpy as np
import pytest

from volplatform.models import HestonParams, heston_price
from volplatform.models.heston_cos import heston_price_cos

K = np.linspace(60, 150, 19)
TS = (7 / 365, 0.1, 0.5, 1.0, 3.0)


def _worst(p):
    return max(
        np.abs(
            heston_price_cos(100, K, T, 0.03, 0.01, p, "put")
            - heston_price(100, K, T, 0.03, 0.01, p, "put")
        ).max()
        for T in TS
    )


@pytest.mark.parametrize(
    "p",
    [
        HestonParams(0.04, 2.0, 0.04, 0.5, -0.7),  # Feller ratio 1.6
        HestonParams(0.01, 5.0, 0.06, 0.3, 0.0),  # low v0, short dates
        HestonParams(0.04, 1.0, 0.09, 1.0, -0.5),  # ratio 5.6
        HestonParams(0.04, 1.5, 0.04, 1.1, -0.8),  # ratio 10
    ],
)
def test_cos_matches_quad_within_contract(p):
    assert _worst(p) < 1e-7


def test_cos_degrades_gracefully_far_past_feller():
    # ratio 56: the documented harder regime
    assert _worst(HestonParams(0.09, 0.5, 0.04, 1.5, -0.95)) < 1e-6


def test_call_put_parity_and_scalar():
    p = HestonParams(0.04, 2.0, 0.04, 0.5, -0.7)
    c = heston_price_cos(100, K, 0.7, 0.03, 0.01, p, "call")
    pu = heston_price_cos(100, K, 0.7, 0.03, 0.01, p, "put")
    assert np.allclose(c - pu, 100 * np.exp(-0.007) - K * np.exp(-0.021), atol=1e-10)
    assert isinstance(heston_price_cos(100, 100, 0.7, 0.03, 0.01, p, "call"), float)
