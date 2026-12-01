import numpy as np
import pytest

from volplatform.hedging import (
    HedgeSetup,
    bs_delta_hedge,
    cvar,
    hedge_loss,
    no_hedge,
    simulate,
    summary,
)
from volplatform.models import HestonParams

HESTON = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7)
NEAR_BS = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-3, rho=0.0)


def test_paths_are_martingales_and_variance_nonnegative():
    setup = HedgeSetup(HESTON)
    p = simulate(setup, 100_000, seed=1)
    assert p.S.shape == (100_000, 31) and (p.v >= 0).all()
    se = p.S[:, -1].std() / np.sqrt(len(p.S))
    assert abs(p.S[:, -1].mean() - 100.0) < 4 * se


def test_unhedged_loss_mean_is_the_model_price():
    setup = HedgeSetup(HESTON)
    p = simulate(setup, 200_000, seed=2)
    L = hedge_loss(p, no_hedge(p, setup), setup)
    assert abs(L.mean() - setup.model_price()) < 4 * L.std() / np.sqrt(len(L))


def test_delta_hedging_in_black_scholes_world_almost_replicates():
    """xi -> 0: Heston becomes Black-Scholes; daily delta hedging leaves discretisation error."""
    setup = HedgeSetup(NEAR_BS)
    p = simulate(setup, 50_000, seed=3)
    L = hedge_loss(p, bs_delta_hedge(p, setup, sigma=0.2), setup)
    assert L.mean() == pytest.approx(setup.model_price(), abs=0.02)
    assert L.std() < 0.25 * hedge_loss(p, no_hedge(p, setup), setup).std()


def test_costs_increase_loss_by_the_trading_bill():
    setup0, setup1 = HedgeSetup(HESTON), HedgeSetup(HESTON, cost=0.001)
    p = simulate(setup0, 20_000, seed=4)
    d = bs_delta_hedge(p, setup0)
    extra = hedge_loss(p, d, setup1) - hedge_loss(p, d, setup0)
    assert (extra >= 0).all() and extra.mean() > 0


def test_cvar_is_tail_mean():
    x = np.arange(100.0)
    assert cvar(x, 0.95) == pytest.approx(np.mean(x[95:]), abs=0.5)
    assert set(summary(x)) == {"mean", "std", "cvar95", "p99"}


def test_deep_hedger_beats_no_hedge_and_learns_a_delta_like_policy():
    pytest.importorskip("torch")
    from volplatform.hedging.deep import deep_hedge, train_deep_hedger

    setup = HedgeSetup(HESTON, cost=0.0005, n_steps=10)
    train = simulate(setup, 20_000, seed=5)
    test = simulate(setup, 20_000, seed=6)
    policy, _ = train_deep_hedger(setup, train, iters=400, batch=4096, device="cpu",
                                  log=lambda *_: None)  # fmt: skip
    deep = hedge_loss(test, deep_hedge(policy, test, setup), setup)
    naked = hedge_loss(test, no_hedge(test, setup), setup)
    assert cvar(deep) < 0.6 * cvar(naked)
    d = deep_hedge(policy, test, setup)
    assert np.median(d[:, 0]) == pytest.approx(0.5, abs=0.15)  # ATM call: delta near 1/2
