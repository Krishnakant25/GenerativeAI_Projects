import numpy as np
import pytest

from volplatform.contracts import (
    PayoffError,
    price_payoff_bs,
    price_payoff_heston,
    replicate,
)
from volplatform.models import HestonParams, simulate_heston_qe
from volplatform.pricing import bs_price

pytestmark = pytest.mark.ocaml
ARGS = (100.0, 0.75, 0.03, 0.01)  # S, T, r, q


def test_butterfly_equals_sum_of_legs():
    got = price_payoff_bs("call(95) - 2*call(100) + call(105)", *ARGS, 0.25)
    legs = [bs_price(100, k, 0.75, 0.03, 0.01, 0.25, "call") for k in (95, 100, 105)]
    assert got == pytest.approx(legs[0] - 2 * legs[1] + legs[2], abs=1e-12)


def test_put_via_replication_is_black_scholes_put():
    assert price_payoff_bs("put(110)", *ARGS, 0.3) == pytest.approx(
        bs_price(100, 110, 0.75, 0.03, 0.01, 0.3, "put"), abs=1e-10
    )


def test_stock_and_bond_are_model_free():
    assert price_payoff_bs("S", *ARGS, 0.3) == pytest.approx(100 * np.exp(-0.01 * 0.75))
    assert price_payoff_bs("50", *ARGS, 0.3) == pytest.approx(50 * np.exp(-0.03 * 0.75))


def test_exotic_payoff_matches_heston_monte_carlo():
    payoff = "min(max(S - 90, 0), 25) - 0.5*put(85) + 2"
    p = HestonParams(0.04, 2.0, 0.04, 0.5, -0.7)
    fourier = price_payoff_heston(payoff, *ARGS, p)
    rep = replicate(payoff)
    st = simulate_heston_qe(100.0, 0.75, 0.03, 0.01, p, 60, 200_000, np.random.default_rng(5))
    y = np.exp(-0.03 * 0.75) * rep.payoff(st)
    assert abs(y.mean() - fourier) < 4 * y.std(ddof=1) / np.sqrt(len(y))


def test_nonlinear_payoff_is_a_type_error():
    with pytest.raises(PayoffError, match="piecewise-linear"):
        replicate("S * call(100)")


def test_parse_error_is_reported():
    with pytest.raises(PayoffError):
        replicate("call(100")
