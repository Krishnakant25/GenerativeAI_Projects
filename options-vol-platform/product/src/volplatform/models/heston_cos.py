"""Fast Heston pricing with the COS method (Fang & Oosterlee, 2008).

The quad-based `heston_price` integrates once per strike: accurate, but too slow inside an
optimiser. COS expands the density of y = ln(S_T/K) in a cosine series on a truncated
interval [a, b]; the coefficients come straight from the characteristic function, and the
put payoff's cosine coefficients have a closed form. One matrix product then prices every
strike of an expiry at once.

Puts are priced by COS (their payoff is bounded, so truncation error is tiny) and calls by
put-call parity: the standard way to avoid COS's error on deep in-the-money calls.
"""

from __future__ import annotations

import numpy as np

from volplatform.models.heston import HestonParams, heston_charfn


def default_settings(p: HestonParams) -> tuple[int, float]:
    """(series terms, interval half-width in std devs) from the Feller ratio xi^2/(2 kappa theta).

    Past the Feller boundary variance piles up near zero: the log-price density gets a sharp
    peak (needs more terms) and fat tails (needs a wider interval, mostly at long T).
    Measured against the quad pricer, itself within 1e-10 of QuantLib, for S = 100,
    T from 1 week to 3 years, K 60-150: ratio <= 10 gives < 1e-7; ratio ~56 gives < 1e-6.
    Calibration uses COS only to search; reported prices are re-checked with quad.
    """
    ratio = p.xi**2 / (2 * p.kappa * p.theta)
    return (2048, 16.0) if ratio <= 10 else (8192, 20.0)


def _put_cos(S, K, T, r, q, p: HestonParams, n: int, L: float) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, float))
    x = np.log(S / K)
    # First cumulant of ln(S_T/S) and a generous width from the average variance.
    ek = np.exp(-p.kappa * T)
    c1 = (r - q) * T + (1 - ek) * (p.theta - p.v0) / (2 * p.kappa) - 0.5 * p.theta * T
    vbar = p.theta + (p.v0 - p.theta) * (1 - ek) / (p.kappa * T)
    # Vol-of-vol fattens the tails (strongly so with rho near -1), so the width grows
    # linearly in xi. Tuned against the quad pricer, which matches QuantLib to 1e-10.
    w = L * np.sqrt(max(vbar, 1e-4) * T) * (1 + p.xi)
    a = x + c1 - w  # per-strike interval for y = ln(S_T/K); b - a = 2w for every strike
    b = x + c1 + w
    # The put pays (K - S_T)^+ = K (1 - e^y) for y < 0, so integrate over [c, d] = [a, min(b, 0)].
    c, d = a, np.minimum(b, 0.0)
    live = c < d  # deep OTM puts whose whole interval sits above 0 are worth ~0
    k = np.arange(n)
    u = k * np.pi / (2 * w)
    phi = heston_charfn(u, T, r, q, p)
    # x - a = w - c1 is the same for all strikes, so this factor is a vector over k.
    base = np.real(phi * np.exp(1j * u * (w - c1)))
    base[0] *= 0.5
    U = u[:, None]
    ud, uc = U * (d - a), U * (c - a)
    # chi_k(c, d) = int_c^d e^y cos(u (y - a)) dy;  psi_k(c, d) = int_c^d cos(u (y - a)) dy
    chi = (
        np.cos(ud) * np.exp(d) - np.cos(uc) * np.exp(c)
        + U * (np.sin(ud) * np.exp(d) - np.sin(uc) * np.exp(c))
    ) / (1 + U**2)  # fmt: skip
    psi = np.empty_like(ud)
    psi[0] = d - c
    psi[1:] = (np.sin(ud[1:]) - np.sin(uc[1:])) / U[1:]
    vk = 2.0 / (2 * w) * K[None, :] * (psi - chi)
    out = np.exp(-r * T) * (base @ vk)
    return np.where(live, out, 0.0)


def heston_price_cos(
    S, K, T, r, q, params: HestonParams, option_type: str, n: int | None = None,
    L: float | None = None,
):  # fmt: skip
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    scalar = np.ndim(K) == 0
    n0, L0 = default_settings(params)
    n, L = n or n0, L or L0
    Ks = np.atleast_1d(np.asarray(K, float))
    puts = np.maximum(_put_cos(S, Ks, T, r, q, params, n, L), 0.0)
    puts = np.maximum(puts, Ks * np.exp(-r * T) - S * np.exp(-q * T))
    out = puts if option_type == "put" else puts + S * np.exp(-q * T) - Ks * np.exp(-r * T)
    return float(out[0]) if scalar else out
