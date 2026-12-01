"""Finite-difference Greeks: an independent check on the closed forms.

Central differences on `bs_price`. Steps are relative to each input's scale so one `h`
works across strikes and maturities.
"""

from __future__ import annotations

import numpy as np

from volplatform.pricing.black_scholes import Greeks, bs_price


def fd_greeks(S, K, T, r, q, sigma, option_type: str, h: float = 1e-4) -> Greeks:
    """Greeks by bumping inputs. Requires T > h*T (i.e. T > 0) so the theta bump stays positive."""

    def price(**bump):
        args = {"S": S, "K": K, "T": T, "r": r, "q": q, "sigma": sigma} | bump
        return np.asarray(bs_price(**args, option_type=option_type))

    S_a, T_a, sig_a = (np.asarray(x, dtype=float) for x in (S, T, sigma))
    hs = h * S_a
    ht = h * T_a
    hv = h * np.maximum(sig_a, 1e-2)
    hr = h

    v0 = price()
    up_s, dn_s = price(S=S_a + hs), price(S=S_a - hs)
    delta = (up_s - dn_s) / (2 * hs)
    # Second difference: rounding error grows like eps*V/h^2, truncation like h^2. With a
    # relative step of 1e-4 both stay far below the 1e-4 test tolerance.
    gamma = (up_s - 2 * v0 + dn_s) / (hs * hs)
    vega = (price(sigma=sig_a + hv) - price(sigma=sig_a - hv)) / (2 * hv)
    theta = -(price(T=T_a + ht) - price(T=T_a - ht)) / (2 * ht)
    rho = (price(r=np.asarray(r) + hr) - price(r=np.asarray(r) - hr)) / (2 * hr)

    scalar = all(np.ndim(x) == 0 for x in (S, K, T, r, q, sigma))
    vals = (delta, gamma, vega, theta, rho)
    return Greeks(*(float(v) if scalar else v for v in vals))
