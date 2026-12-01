"""Monte Carlo pricing of European options under geometric Brownian motion.

The terminal price is simulated exactly (no time stepping):
    S_T = S * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)
and the price is the discounted mean payoff. The standard error is std / sqrt(N), so 4x the
paths halves the error. Two variance-reduction methods:

- antithetic: pair every Z with -Z. The pair average is one sample; the error uses the pair
  averages because the two halves of a pair are not independent.
- control: X = e^{-rT} S_T has a known mean S e^{-qT}. Correct the payoff mean by
  beta * (mean(X) - S e^{-qT}), with beta = Cov(Y, X) / Var(X) estimated from the sample.

backend="auto" uses the Rust core (parallel, its own RNG streams) when it is installed.
Both backends are unbiased and agree within their standard errors; they use different
random numbers, so they are not bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from volplatform._accel import HAVE_RUST, rust

Method = Literal["plain", "antithetic", "control"]
_METHOD_CODE = {"plain": 0, "antithetic": 1, "control": 2}


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    n_paths: int


def simulate_gbm_terminal(
    S, T, r, q, sigma, n_paths: int, rng: np.random.Generator, antithetic: bool = False
) -> np.ndarray:
    """Exact draws of S_T. With antithetic=True the second half mirrors the first."""
    if antithetic:
        z = rng.standard_normal(n_paths // 2)
        z = np.concatenate([z, -z])
    else:
        z = rng.standard_normal(n_paths)
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def _payoff(st: np.ndarray, K, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(st - K, 0.0)
    if option_type == "put":
        return np.maximum(K - st, 0.0)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def mc_price_european(
    S,
    K,
    T,
    r,
    q,
    sigma,
    option_type: str,
    n_paths: int,
    rng: np.random.Generator,
    method: Method = "plain",
    backend: Literal["auto", "python", "rust"] = "auto",
) -> MCResult:
    if method not in _METHOD_CODE:
        raise ValueError(f"unknown method {method!r}")
    use_rust = backend == "rust" or (backend == "auto" and HAVE_RUST)
    if use_rust:
        if not HAVE_RUST:
            raise RuntimeError("Rust backend requested but volcore is not installed")
        seed = int(rng.integers(0, 2**63 - 1))
        price, se, n = rust.mc_gbm_european(
            float(S), float(K), float(T), float(r), float(q), float(sigma),
            option_type == "call", int(n_paths), seed, _METHOD_CODE[method],
        )  # fmt: skip
        return MCResult(price, se, n)

    disc = np.exp(-r * T)
    if method == "antithetic":
        half = n_paths // 2
        st = simulate_gbm_terminal(S, T, r, q, sigma, 2 * half, rng, antithetic=True)
        y = disc * _payoff(st, K, option_type)
        pairs = 0.5 * (y[:half] + y[half:])
        return MCResult(float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(half)), half)

    st = simulate_gbm_terminal(S, T, r, q, sigma, n_paths, rng)
    y = disc * _payoff(st, K, option_type)
    if method == "plain":
        return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n_paths)), n_paths)

    x = disc * st
    cov = np.cov(y, x, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    adjusted = y - beta * (x - S * np.exp(-q * T))
    return MCResult(float(adjusted.mean()), float(adjusted.std(ddof=1) / np.sqrt(n_paths)), n_paths)
