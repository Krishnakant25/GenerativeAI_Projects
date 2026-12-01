"""Heston stochastic-volatility model: parameters, characteristic function, Fourier price.

    dS/S = (r - q) dt + sqrt(v) dW1
    dv   = kappa (theta - v) dt + xi sqrt(v) dW2,     corr(dW1, dW2) = rho

v0     initial variance (0.04 = 20% vol)
kappa  speed of mean reversion of variance
theta  long-run variance
xi     vol-of-vol: how much variance itself moves; xi -> 0 gives Black-Scholes
rho    spot/vol correlation; rho < 0 (equities) makes the smile skew downward

Pricing uses the characteristic function phi(u) = E[exp(i u ln(S_T/S))] and Fourier
inversion (Gil-Pelaez, combined into one integral):

    C = (S e^{-qT} - K e^{-rT}) / 2
        + (e^{-rT} / pi) * Int_0^inf Re[ e^{-iuk} (S phi(u - i) - K phi(u)) / (iu) ] du,
    k = ln(K/S)

phi uses the "little Heston trap" form (Albrecher et al. 2007): the same function as
Heston's original, but its complex logarithm stays on one branch, so it is continuous in u
and stable for long maturities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def feller_ok(self) -> bool:
        """Feller condition: 2 kappa theta > xi^2 keeps the variance strictly positive."""
        return 2 * self.kappa * self.theta > self.xi**2


def heston_charfn(u, T, r, q, params: HestonParams) -> np.ndarray:
    """Characteristic function of ln(S_T / S) (complex u allowed)."""
    v0, kappa, theta, xi, rho = (
        params.v0,
        params.kappa,
        params.theta,
        params.xi,
        params.rho,
    )
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g2 = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = (r - q) * iu * T + kappa * theta / xi**2 * (
        (b - d) * T - 2.0 * np.log((1.0 - g2 * e) / (1.0 - g2))
    )
    D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g2 * e)
    return np.exp(C + D * v0)


def _call_one(S, K, T, r, q, params: HestonParams) -> float:
    k = np.log(K / S)

    def integrand(u):
        num = S * heston_charfn(u - 1j, T, r, q, params) - K * heston_charfn(u, T, r, q, params)
        return float(np.real(np.exp(-1j * u * k) * num / (1j * u)))

    integral, _ = quad(integrand, 0.0, np.inf, limit=200, epsabs=1e-12, epsrel=1e-10)
    return 0.5 * (S * np.exp(-q * T) - K * np.exp(-r * T)) + np.exp(-r * T) / np.pi * integral


def heston_price(S, K, T, r, q, params: HestonParams, option_type: str):
    """European price under Heston. Vectorised over K (one integral per strike).

    Puts come from put-call parity, which holds model-free.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    scalar = np.ndim(K) == 0
    Ks = np.atleast_1d(np.asarray(K, dtype=float))
    calls = np.array([_call_one(S, k, T, r, q, params) for k in Ks])
    # Numerical integration can leave a tiny negative value for far-OTM strikes.
    lower = np.maximum(S * np.exp(-q * T) - Ks * np.exp(-r * T), 0.0)
    calls = np.clip(calls, lower, S * np.exp(-q * T))
    out = calls if option_type == "call" else calls - S * np.exp(-q * T) + Ks * np.exp(-r * T)
    return float(out[0]) if scalar else out
