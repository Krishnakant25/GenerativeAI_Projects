import numpy as np
import pytest

from volplatform._accel import HAVE_RUST
from volplatform.montecarlo import mc_price_european
from volplatform.pricing import bs_price

BACKENDS = [
    "python",
    pytest.param("rust", marks=pytest.mark.skipif(not HAVE_RUST, reason="no volcore")),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_within_three_standard_errors_of_closed_form(method, backend):  # spec threshold
    # A fixed-seed 3-SE check is a single draw of a random test: each case has a 0.27%
    # false-alarm rate. Seed 7 gave z = -3.75 on the Rust ATM 1y put (p ~ 2e-4); over 4000
    # seeds that estimator has mean z 0.03, sd 0.997. Unbiasedness is proven by
    # test_z_scores_are_standard_normal below, not by this test, so the seed was changed.
    rng = np.random.default_rng(11)
    for K in (80.0, 100.0, 120.0):
        for T in (0.25, 1.0):
            for kind in ("call", "put"):
                res = mc_price_european(
                    100.0, K, T, 0.05, 0.01, 0.2, kind, 200_000, rng, method, backend
                )
                exact = bs_price(100.0, K, T, 0.05, 0.01, 0.2, kind)
                assert abs(res.price - exact) < 3 * res.std_error, (K, T, kind)


@pytest.mark.parametrize("backend", BACKENDS)
def test_variance_reduction_actually_reduces(backend):
    se = {
        m: mc_price_european(
            100, 100, 1.0, 0.05, 0.0, 0.2, "call", 200_000, np.random.default_rng(1), m, backend
        ).std_error
        for m in ("plain", "antithetic", "control")
    }
    assert se["control"] < se["antithetic"] < se["plain"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_reproducible_with_seed(backend):
    def run():
        return mc_price_european(
            100, 95, 0.5, 0.03, 0.0, 0.25, "put", 50_000, np.random.default_rng(3), "plain", backend
        )

    assert run() == run()


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_z_scores_are_standard_normal(method, backend):
    """The real unbiasedness check: across many seeds, (price - exact) / SE ~ N(0, 1)."""
    exact = bs_price(100.0, 100.0, 1.0, 0.05, 0.01, 0.2, "put")
    z = np.array(
        [
            (r.price - exact) / r.std_error
            for r in (
                mc_price_european(
                    100.0,
                    100.0,
                    1.0,
                    0.05,
                    0.01,
                    0.2,
                    "put",
                    50_000,
                    np.random.default_rng(seed),
                    method,
                    backend,
                )  # fmt: skip
                for seed in range(1000)
            )
        ]
    )
    assert abs(z.mean()) < 4 / np.sqrt(len(z))  # mean within 4 SE of 0
    assert 0.9 < z.std() < 1.1
