"""P10 risk engine: book Greeks, scenario grids, historical VaR / ES, P&L attribution.

Model: every option is valued with Black-Scholes at a volatility read from a vol surface
(flat, or an SVI/SSVI fit from P7). Conventions as everywhere in the project: continuous
r and q, T in years, vega and rho per 1.00 change, theta per year.

Vol dynamics under a spot move: **sticky strike**. Each option keeps the vol its strike
had on the base surface; a scenario moves spot and shifts all vols in parallel. This is
the assumption under which Black-Scholes Greeks are the right first-order explain, so the
attribution below reconciles with small residuals; a sticky-moneyness book would show a
systematic residual (the "vanna from the smile"), which is reported, not hidden.

P&L attribution between two market states:
    actual  = V(m1) - V(m0)                          (full revaluation)
    explain = delta dS + 1/2 gamma dS^2 + vega dsigma + theta dt
    unexplained = actual - explain                    (so the columns always reconcile)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from volplatform.pricing import bs_greeks, bs_price

VolFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (k = ln(K/F), T) -> sigma


def flat_vol(sigma: float) -> VolFn:
    return lambda k, T: np.full(np.broadcast(k, T).shape, float(sigma))


def surface_vol(fit) -> VolFn:
    """Adapter for a P7 `SurfaceFit` (anything with .iv(k, T))."""
    return lambda k, T: np.asarray(fit.iv(k, T), float)


@dataclass(frozen=True)
class Position:
    kind: Literal["call", "put", "stock"]
    qty: float
    strike: float = 0.0
    expiry: float = 0.0  # years from the base date
    label: str = ""


@dataclass(frozen=True)
class Market:
    spot: float
    r: float
    q: float
    vol: VolFn
    vol_shift: float = 0.0  # parallel shift added to every vol (scenarios)
    elapsed: float = 0.0  # years since the base date (time decay)
    ref_spot: float | None = None  # spot the vol surface is anchored to (sticky strike)

    def __post_init__(self):
        if self.ref_spot is None:
            object.__setattr__(self, "ref_spot", self.spot)

    def bumped(self, spot_ret: float = 0.0, vol_shift: float = 0.0, dt: float = 0.0) -> Market:
        """New state: spot * e^{spot_ret}, vols + vol_shift, dt years later (sticky strike)."""
        return replace(
            self,
            spot=self.spot * np.exp(spot_ret),
            vol_shift=self.vol_shift + vol_shift,
            elapsed=self.elapsed + dt,
        )

    def leg_vol(self, strike, T):
        """Sticky-strike vol: read at the strike's moneyness on the ANCHOR forward."""
        F0 = self.ref_spot * np.exp((self.r - self.q) * T)
        k = np.log(np.asarray(strike, float) / F0)
        return np.maximum(np.asarray(self.vol(k, np.asarray(T, float))) + self.vol_shift, 1e-4)


@dataclass
class Book:
    positions: list[Position] = field(default_factory=list)

    def options(self) -> list[Position]:
        return [p for p in self.positions if p.kind != "stock"]

    def _arrays(self, m: Market):
        opts = self.options()
        K = np.array([p.strike for p in opts], float)
        T = np.array([max(p.expiry - m.elapsed, 0.0) for p in opts], float)
        q = np.array([p.qty for p in opts], float)
        return opts, K, T, q

    def leg_values(self, m: Market) -> np.ndarray:
        out = np.zeros(len(self.positions))
        opts, K, T, _ = self._arrays(m)
        vals = {}
        for kind in ("call", "put"):
            idx = [i for i, p in enumerate(opts) if p.kind == kind]
            if idx:
                sig = m.leg_vol(K[idx], np.maximum(T[idx], 1e-8))
                px = bs_price(m.spot, K[idx], T[idx], m.r, m.q, sig, kind)
                vals.update(zip(idx, np.atleast_1d(px), strict=True))
        j = 0
        for i, p in enumerate(self.positions):
            if p.kind == "stock":
                out[i] = p.qty * m.spot
            else:
                out[i] = p.qty * vals[j]
                j += 1
        return out

    def value(self, m: Market) -> float:
        return float(self.leg_values(m).sum())


GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def greeks_table(book: Book, m: Market) -> pd.DataFrame:
    """Per-leg Greeks (already multiplied by quantity) with a TOTAL row that is their sum."""
    rows = []
    for p in book.positions:
        if p.kind == "stock":
            g = dict(delta=p.qty, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)
        else:
            T = max(p.expiry - m.elapsed, 0.0)
            sig = float(m.leg_vol(p.strike, max(T, 1e-8)))
            gr = bs_greeks(m.spot, p.strike, T, m.r, m.q, sig, p.kind)
            g = {n: p.qty * getattr(gr, n) for n in GREEKS}
        default = "stock" if p.kind == "stock" else f"{p.kind} {p.strike:g} {p.expiry:.3f}y"
        rows.append({"label": p.label or default, "kind": p.kind,
                     "qty": p.qty, **g})  # fmt: skip
    df = pd.DataFrame(rows)
    total = {"label": "TOTAL", "kind": "", "qty": np.nan, **{n: df[n].sum() for n in GREEKS}}
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def scenario_grid(
    book: Book,
    m: Market,
    spot_rets=None,
    vol_shifts=None,
    dt: float = 0.0,
) -> pd.DataFrame:
    """P&L of full revaluation under every (spot return, parallel vol shift) pair.

    Defaults: spot -20%..+20% in 5% steps, vols -10..+10 points in 5-point steps.
    """
    spot_rets = np.linspace(-0.2, 0.2, 9) if spot_rets is None else np.asarray(spot_rets, float)
    vol_shifts = (np.array([-0.1, -0.05, 0.0, 0.05, 0.1]) if vol_shifts is None
                  else np.asarray(vol_shifts, float))  # fmt: skip
    base = book.value(m)
    data = [[book.value(m.bumped(s, v, dt)) - base for v in vol_shifts] for s in spot_rets]
    return pd.DataFrame(
        data,
        index=pd.Index(np.round(spot_rets, 6), name="spot_ret"),
        columns=pd.Index(np.round(vol_shifts, 6), name="vol_shift"),
    )


@dataclass(frozen=True)
class VaRResult:
    var: float  # loss not exceeded with probability `level` (positive number = loss)
    es: float  # expected shortfall: mean loss beyond VaR
    level: float
    pnl: np.ndarray = field(repr=False)


def historical_var(
    book: Book, m: Market, spot_rets, vol_shifts=None, level: float = 0.99,
    horizon: float = 1 / 365,
) -> VaRResult:  # fmt: skip
    """Full-revaluation historical-simulation VaR/ES over the given scenario set."""
    spot_rets = np.asarray(spot_rets, float)
    vol_shifts = np.zeros_like(spot_rets) if vol_shifts is None else np.asarray(vol_shifts, float)
    base = book.value(m)
    pnl = np.array(
        [book.value(m.bumped(s, v, horizon)) - base for s, v in zip(spot_rets, vol_shifts,
                                                                    strict=True)]
    )  # fmt: skip
    var = -float(np.quantile(pnl, 1 - level))
    es = -float(pnl[pnl <= -var].mean())
    return VaRResult(var, es, level, pnl)


def attribute_pnl(book: Book, m0: Market, m1: Market) -> dict:
    """Taylor explain of the move m0 -> m1 against full revaluation; columns reconcile exactly."""
    g = greeks_table(book, m0).iloc[-1]
    dS = m1.spot - m0.spot
    dsig = m1.vol_shift - m0.vol_shift
    dt = m1.elapsed - m0.elapsed
    parts = {
        "delta": g["delta"] * dS,
        "gamma": 0.5 * g["gamma"] * dS**2,
        "vega": g["vega"] * dsig,
        "theta": g["theta"] * dt,
    }
    actual = book.value(m1) - book.value(m0)
    parts["unexplained"] = actual - sum(parts.values())
    parts["actual"] = actual
    return {k: float(v) for k, v in parts.items()}
