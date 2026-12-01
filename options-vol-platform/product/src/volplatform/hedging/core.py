"""Hedging a short European call under Heston, with transaction costs.

The desk has sold one call (strike K, maturity T) and trades only the underlying, at
n_steps equally spaced dates. At each date t_i it holds delta_i shares until t_{i+1}.
The hedging loss on a path (rates and dividends set to zero, so prices are already
"discounted"; stated in HedgeSetup) is

    L = payoff(S_T) - sum_i delta_i (S_{i+1} - S_i) + cost * sum_i |delta_i - delta_{i-1}| S_i
                                                     + cost * |delta_{n-1}| S_T   (unwind)

with delta_{-1} = 0. Strategies are compared on the SAME simulated paths with the SAME
cost and the SAME risk measure: CVaR at level alpha (the mean of the worst (1 - alpha)
share of losses). The premium needed to make the trade acceptable under that measure is
CVaR(L); a better hedge needs a smaller premium.

Heston with a stock-only hedge is an incomplete market: no strategy removes all risk.
That is why the comparison is about the distribution of L, not about reaching zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volplatform.models.heston import HestonParams, heston_price
from volplatform.models.heston_qe import simulate_heston_paths
from volplatform.pricing import bs_greeks
from volplatform.vol import implied_vol


@dataclass(frozen=True)
class HedgeSetup:
    params: HestonParams
    S0: float = 100.0
    K: float = 100.0
    T: float = 30 / 365
    n_steps: int = 30
    cost: float = 0.0  # proportional, e.g. 0.0005 = 5 bp of traded notional
    # r = q = 0 throughout: prices are in discounted units.

    @property
    def times(self) -> np.ndarray:
        return np.linspace(0.0, self.T, self.n_steps + 1)

    def model_price(self) -> float:
        return float(heston_price(self.S0, self.K, self.T, 0.0, 0.0, self.params, "call"))

    def implied_vol(self) -> float:
        """Black-Scholes vol that reproduces the Heston price (what a desk would quote)."""
        return implied_vol(self.model_price(), self.S0, self.K, self.T, 0.0, 0.0, "call")


@dataclass(frozen=True)
class Paths:
    S: np.ndarray  # (n_paths, n_steps + 1)
    v: np.ndarray  # (n_paths, n_steps + 1) instantaneous variance


def simulate(setup: HedgeSetup, n_paths: int, seed: int) -> Paths:
    S, v = simulate_heston_paths(
        setup.S0, setup.T, 0.0, 0.0, setup.params, setup.n_steps, n_paths,
        np.random.default_rng(seed),
    )  # fmt: skip
    return Paths(S, v)


def hedge_loss(paths: Paths, deltas: np.ndarray, setup: HedgeSetup) -> np.ndarray:
    """Loss per path for holdings `deltas` of shape (n_paths, n_steps)."""
    S = paths.S
    payoff = np.maximum(S[:, -1] - setup.K, 0.0)
    gains = (deltas * np.diff(S, axis=1)).sum(1)
    prev = np.concatenate([np.zeros((len(S), 1)), deltas[:, :-1]], axis=1)
    trading = (np.abs(deltas - prev) * S[:, :-1]).sum(1) + np.abs(deltas[:, -1]) * S[:, -1]
    return payoff - gains + setup.cost * trading


def cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Mean of the worst (1 - alpha) share of losses."""
    q = np.quantile(losses, alpha)
    tail = losses[losses >= q]
    return float(tail.mean())


def summary(losses: np.ndarray, alpha: float = 0.95) -> dict:
    return {
        "mean": float(losses.mean()),
        "std": float(losses.std()),
        f"cvar{int(alpha * 100)}": cvar(losses, alpha),
        "p99": float(np.quantile(losses, 0.99)),
    }


# ---------- benchmark strategies ----------


def no_hedge(paths: Paths, setup: HedgeSetup) -> np.ndarray:
    return np.zeros((len(paths.S), setup.n_steps))


def bs_delta_hedge(paths: Paths, setup: HedgeSetup, sigma: float | None = None) -> np.ndarray:
    """Black-Scholes delta at a fixed vol (default: the option's own implied vol)."""
    sigma = setup.implied_vol() if sigma is None else sigma
    tau = setup.T - setup.times[:-1]  # time left at each rebalancing date
    S = paths.S[:, :-1]
    g = bs_greeks(S, setup.K, tau[None, :], 0.0, 0.0, sigma, "call")
    return np.asarray(g.delta)


def bs_delta_hedge_local_vol(paths: Paths, setup: HedgeSetup) -> np.ndarray:
    """Black-Scholes delta re-struck at the current instantaneous vol sqrt(v_t).

    A practitioner's "use today's vol" heuristic; it uses the same state information (v_t)
    that the deep hedger sees, so the comparison is not just "more information wins".
    """
    tau = setup.T - setup.times[:-1]
    S, vol = paths.S[:, :-1], np.sqrt(np.maximum(paths.v[:, :-1], 1e-8))
    g = bs_greeks(S, setup.K, np.broadcast_to(tau, S.shape), 0.0, 0.0, vol, "call")
    return np.asarray(g.delta)
