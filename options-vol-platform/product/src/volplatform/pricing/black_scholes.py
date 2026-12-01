"""Black-Scholes-Merton prices and closed-form Greeks for European options.

Conventions (ADR-0001): continuous rates `r` and dividend yield `q`, `T` in years,
vega and rho per 1.00 change, theta per year (calendar time, i.e. -dV/dT).

All functions broadcast over their array inputs. Scalar inputs give Python floats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

ArrayLike = float | np.ndarray

_SQRT_2PI = np.sqrt(2.0 * np.pi)


@dataclass(frozen=True)
class Greeks:
    delta: ArrayLike
    gamma: ArrayLike
    vega: ArrayLike
    theta: ArrayLike
    rho: ArrayLike


def _phi(x: np.ndarray) -> np.ndarray:
    """Standard normal density."""
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _sign(option_type: str) -> int:
    if option_type == "call":
        return 1
    if option_type == "put":
        return -1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _prepare(S, K, T, r, q, sigma):
    # atleast_1d so masked assignment works for scalar inputs too; _out() unwraps them.
    S, K, T, r, q, sigma = (
        np.array(x, dtype=float)
        for x in np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(v, float)) for v in (S, K, T, r, q, sigma))
        )
    )
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("S and K must be positive")
    if np.any(sigma < 0):
        raise ValueError("sigma must be non-negative")
    return S, K, T, r, q, sigma


def _out(x: np.ndarray, scalar: bool) -> ArrayLike:
    return float(x.reshape(-1)[0]) if scalar else x


def _is_scalar(*xs) -> bool:
    return all(np.ndim(x) == 0 for x in xs)


def _d1_d2(S, K, T, r, q, sigma) -> tuple[np.ndarray, np.ndarray]:
    """d1, d2 for valid inputs (T > 0, sigma > 0). Reused by the implied-vol solver."""
    S, K, T, r, q, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma))
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    return d1, d1 - sq


def bs_price(S, K, T, r, q, sigma, option_type: str) -> ArrayLike:
    """Black-Scholes-Merton price of a European call or put.

    At or past expiry (T <= 0) returns intrinsic value. With sigma == 0 the price is the
    discounted intrinsic value of the forward (no uncertainty left).
    """
    w = _sign(option_type)
    scalar = _is_scalar(S, K, T, r, q, sigma)
    S, K, T, r, q, sigma = _prepare(S, K, T, r, q, sigma)

    Tc = np.maximum(T, 0.0)
    df_q, df_r = np.exp(-q * Tc), np.exp(-r * Tc)
    # Degenerate cases: no time or no volatility -> deterministic payoff.
    degenerate = (T <= 0) | (sigma == 0)
    price = np.maximum(w * (S * df_q - K * df_r), 0.0)

    ok = ~degenerate
    if np.any(ok):
        d1, d2 = _d1_d2(S[ok], K[ok], T[ok], r[ok], q[ok], sigma[ok])
        price[ok] = w * (S[ok] * df_q[ok] * ndtr(w * d1) - K[ok] * df_r[ok] * ndtr(w * d2))
    return _out(price, scalar)


def bs_greeks(S, K, T, r, q, sigma, option_type: str) -> Greeks:
    """Closed-form Greeks. Finite at expiry: delta is 0/±1 (±0.5 at the money), rest zero."""
    w = _sign(option_type)
    scalar = _is_scalar(S, K, T, r, q, sigma)
    S, K, T, r, q, sigma = _prepare(S, K, T, r, q, sigma)
    shape = S.shape

    delta = np.zeros(shape)
    gamma = np.zeros(shape)
    vega = np.zeros(shape)
    theta = np.zeros(shape)
    rho = np.zeros(shape)

    expired = T <= 0
    # At expiry the payoff is a step in S: delta 1 (call ITM), -1 (put ITM), half at the money.
    itm = w * (S - K)
    delta[expired] = np.where(itm[expired] > 0, w, np.where(itm[expired] == 0, 0.5 * w, 0.0))

    # Zero vol before expiry: deterministic, exercised iff the forward is in the money.
    novol = (~expired) & (sigma == 0)
    if np.any(novol):
        s, k, t, rr, qq = S[novol], K[novol], T[novol], r[novol], q[novol]
        dq, dr = np.exp(-qq * t), np.exp(-rr * t)
        ex = w * (s * dq - k * dr) > 0
        delta[novol] = np.where(ex, w * dq, 0.0)
        theta[novol] = np.where(ex, w * (qq * s * dq - rr * k * dr), 0.0)
        rho[novol] = np.where(ex, w * k * t * dr, 0.0)

    ok = (~expired) & (sigma > 0)
    if np.any(ok):
        s, k, t, rr, qq, sg = S[ok], K[ok], T[ok], r[ok], q[ok], sigma[ok]
        d1, d2 = _d1_d2(s, k, t, rr, qq, sg)
        dq, dr = np.exp(-qq * t), np.exp(-rr * t)
        sqrt_t = np.sqrt(t)
        pdf = _phi(d1)
        delta[ok] = w * dq * ndtr(w * d1)
        gamma[ok] = dq * pdf / (s * sg * sqrt_t)
        vega[ok] = s * dq * pdf * sqrt_t
        theta[ok] = (
            -s * dq * pdf * sg / (2.0 * sqrt_t)
            - w * rr * k * dr * ndtr(w * d2)
            + w * qq * s * dq * ndtr(w * d1)
        )
        rho[ok] = w * k * t * dr * ndtr(w * d2)

    return Greeks(*(_out(x, scalar) for x in (delta, gamma, vega, theta, rho)))
