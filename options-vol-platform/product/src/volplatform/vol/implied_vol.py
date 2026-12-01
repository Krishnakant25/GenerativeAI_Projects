"""Implied volatility: the sigma that makes Black-Scholes reproduce a quoted price.

Algorithm (same as the Rust core):
1. Reject prices outside the no-arbitrage bounds, or with a time value below 1e-12 of
   max(S, K) (below double precision), -> nan (never a fake number).
2. Start Newton from the Brenner-Subrahmanyam guess sigma0 = sqrt(2*pi/T) * price / S.
3. Keep a bracket [lo, hi] around the root. The price is strictly increasing in sigma, so
   the sign of (model - quote) tells which side to shrink. A Newton step that leaves the
   bracket, or a vega below 1e-8 (deep OTM / ITM), is replaced by bisection.
"""

from __future__ import annotations

import math

import numpy as np

from volplatform._accel import HAVE_RUST, rust

LO, HI = 1e-6, 5.0
MIN_TIME_VALUE = 1e-12
_SQRT2 = math.sqrt(2.0)


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _price_vega(s, k, t, r, q, sig, w):
    sq = sig * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * t) / sq
    d2 = d1 - sq
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    price = w * (s * dq * _ncdf(w * d1) - k * dr * _ncdf(w * d2))
    vega = s * dq * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * math.sqrt(t)
    return price, vega


def price_bounds(S, K, T, r, q, option_type: str) -> tuple[float, float]:
    """No-arbitrage (lower, upper) bounds on a European option price."""
    fs, fk = S * math.exp(-q * T), K * math.exp(-r * T)
    if option_type == "call":
        return max(fs - fk, 0.0), fs
    return max(fk - fs, 0.0), fk


def implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Implied volatility of one quote, or nan if no volatility in [1e-6, 5] reproduces it."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    w = 1.0 if option_type == "call" else -1.0
    if not (math.isfinite(price) and S > 0 and K > 0 and T > 0):
        return math.nan
    lb, ub = price_bounds(S, K, T, r, q, option_type)
    if price <= lb or price >= ub:
        return math.nan
    # Time value below double-precision resolution carries no vol information: with an
    # absolute tolerance the solver would "converge" at its starting guess.
    if price - lb < MIN_TIME_VALUE * max(S, K):
        return math.nan

    def f(sig):
        return _price_vega(S, K, T, r, q, sig, w)[0] - price

    lo, hi = LO, HI
    if f(hi) < 0 or f(lo) > 0:
        return math.nan
    sig = min(max(math.sqrt(2 * math.pi / T) * price / S, 0.05), 2.0)
    for _ in range(max_iter):
        p, vega = _price_vega(S, K, T, r, q, sig, w)
        diff = p - price
        if abs(diff) < tol:
            return sig
        if diff > 0:
            hi = sig
        else:
            lo = sig
        newton = sig - diff / vega if vega > 1e-8 else math.nan
        sig = newton if (math.isfinite(newton) and lo < newton < hi) else 0.5 * (lo + hi)
        if hi - lo < 1e-14:
            return sig
    return sig if abs(f(sig)) < max(tol, 1e-8) else math.nan


def implied_vol_vec(prices, S, K, T, r, q, option_type: str, tol: float = 1e-10) -> np.ndarray:
    """Element-wise implied vol over broadcast inputs. Uses the Rust core when available."""
    arrs = np.broadcast_arrays(*(np.asarray(x, float) for x in (prices, S, K, T, r, q)))
    shape = arrs[0].shape
    flat = [np.ascontiguousarray(a.ravel()) for a in arrs]
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if HAVE_RUST:
        out = rust.implied_vol_batch(*flat, option_type == "call", tol, 100)
    else:
        out = np.array([implied_vol(*row, option_type, tol) for row in zip(*flat, strict=True)])
    return np.asarray(out).reshape(shape)
