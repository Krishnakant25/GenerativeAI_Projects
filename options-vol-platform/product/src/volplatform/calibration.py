"""Calibrate Heston to an option chain.

Objective: implied-vol errors, approximated cheaply as price errors divided by market vega,
    residual_i = (C_model_i - C_mkt_i) / vega_mkt_i  ~  sigma_model_i - sigma_mkt_i
so far-OTM quotes (tiny prices) count as much as ATM ones, in vol points, which is how
desks judge a fit. Solved with bounded Levenberg-Marquardt-style least squares
(scipy `least_squares`, trust-region reflective) from several starting points, because the
Heston objective has flat valleys: different (kappa, theta, xi) give near-identical surfaces.

The search prices with COS (fast). The reported fit is recomputed with the quad pricer and a
true implied-vol inversion, so the headline number never depends on the approximation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from volplatform.models.heston import HestonParams, heston_price
from volplatform.models.heston_cos import heston_price_cos
from volplatform.pricing import bs_greeks
from volplatform.vol import implied_vol_vec

# v0, kappa, theta, xi, rho
LOWER = np.array([1e-4, 0.05, 1e-4, 0.05, -0.99])
UPPER = np.array([1.0, 15.0, 1.0, 3.0, 0.99])
STARTS = (
    (0.04, 2.0, 0.04, 0.5, -0.6),
    (0.02, 5.0, 0.06, 1.0, -0.8),
    (0.08, 1.0, 0.03, 0.3, -0.3),
)


@dataclass(frozen=True)
class CalibrationResult:
    params: HestonParams
    iv_rmse: float  # in vol (0.001 = 0.1 vol point), from true IV inversion of quad prices
    iv_max_abs: float
    n_quotes: int
    seconds: float
    n_evals: int
    feller_ok: bool
    residuals: pd.DataFrame = field(repr=False)  # per quote: market iv, model iv, error


def _groups(chain: pd.DataFrame):
    for _, g in chain.groupby("T", sort=True):
        yield g


def _model_prices(chain: pd.DataFrame, p: HestonParams, pricer) -> np.ndarray:
    out = np.empty(len(chain))
    for g in _groups(chain):
        idx = chain.index.get_indexer(g.index)
        T, r, q, S = (float(g[c].iloc[0]) for c in ("T", "r", "q", "spot"))
        for kind in ("call", "put"):
            sel = (g["option_type"] == kind).to_numpy()
            if sel.any():
                out[idx[sel]] = pricer(S, g["strike"].to_numpy()[sel], T, r, q, p, kind)
    return out


def calibrate_heston(chain: pd.DataFrame, starts=STARTS, max_nfev: int = 200) -> CalibrationResult:
    """Fit Heston to a `build_chain` chain (T, strike, option_type, mid, iv, r, q, spot)."""
    c = chain.dropna(subset=["iv"]).reset_index(drop=True)
    if len(c) < 6:
        raise ValueError(f"need at least 6 quotes with an implied vol, got {len(c)}")
    vega = np.asarray(
        bs_greeks(c["spot"].to_numpy(), c["strike"].to_numpy(), c["T"].to_numpy(),
                  c["r"].to_numpy(), c["q"].to_numpy(), c["iv"].to_numpy(), "call").vega
    )  # fmt: skip
    vega = np.maximum(vega, 1e-3 * c["spot"].to_numpy() * np.sqrt(c["T"].to_numpy()) * 0.01)
    mid = c["mid"].to_numpy()

    def resid(x):
        p = HestonParams(*map(float, x))
        return (_model_prices(c, p, heston_price_cos) - mid) / vega

    t0 = time.perf_counter()
    best, n_evals = None, 0
    for x0 in starts:
        sol = least_squares(resid, np.clip(x0, LOWER, UPPER), bounds=(LOWER, UPPER),
                            x_scale="jac", max_nfev=max_nfev, method="trf")  # fmt: skip
        n_evals += sol.nfev
        if best is None or sol.cost < best.cost:
            best = sol
    seconds = time.perf_counter() - t0
    p = HestonParams(*map(float, best.x))

    # Report with the exact pricer and a true IV inversion.
    model = _model_prices(c, p, heston_price)
    model_iv = np.empty(len(c))
    for kind in ("call", "put"):
        sel = (c["option_type"] == kind).to_numpy()
        if sel.any():
            cc = c[sel]
            model_iv[sel] = implied_vol_vec(
                model[sel], cc["spot"], cc["strike"], cc["T"], cc["r"], cc["q"], kind
            )
    err = model_iv - c["iv"].to_numpy()
    res = c[["T", "strike", "option_type", "iv"]].assign(model_iv=model_iv, error=err)
    ok = np.isfinite(err)
    return CalibrationResult(
        params=p,
        iv_rmse=float(np.sqrt(np.mean(err[ok] ** 2))),
        iv_max_abs=float(np.max(np.abs(err[ok]))),
        n_quotes=len(c),
        seconds=seconds,
        n_evals=n_evals,
        feller_ok=p.feller_ok(),
        residuals=res,
    )
