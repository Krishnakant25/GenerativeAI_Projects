"""Static no-arbitrage checks on call-price grids (Python reference for the OCaml checker).

Per expiry, with df = e^{-rT} and forward F:
  lower_bound  C(K) >= max(df (F - K), 0)
  upper_bound  C(K) <= df F
  monotone     C non-increasing in K
  slope        dC/dK >= -df
  butterfly    C convex in K (slopes non-decreasing)
Across expiries, at equal forward moneyness K/F:
  calendar     C / (df F) non-decreasing in T

Each violation reports how much money (per unit) the arbitrage is worth, so a caller can
tell a rounding-level breach from a real one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Expiry:
    t: float
    df: float
    fwd: float
    strikes: np.ndarray
    calls: np.ndarray

    def as_dict(self) -> dict:
        return {
            "t": self.t,
            "df": self.df,
            "fwd": self.fwd,
            "strikes": list(self.strikes),
            "calls": list(self.calls),
        }


def _per_expiry(i: int, e: Expiry, tol: float) -> list[dict]:
    k, c = np.asarray(e.strikes, float), np.asarray(e.calls, float)
    out: list[dict] = []

    def add(kind, strikes, amounts):
        for s, a in zip(strikes, amounts, strict=True):
            if a > tol:
                out.append({"kind": kind, "expiry": i, "strike": float(s), "amount": float(a)})

    add("lower_bound", k, np.maximum(e.df * (e.fwd - k), 0.0) - c)
    add("upper_bound", k, c - e.df * e.fwd)
    slope = np.diff(c) / np.diff(k)
    add("monotone", k[1:], np.diff(c))
    add("slope", k[1:], -e.df - slope)
    add("butterfly", k[1:-1], slope[:-1] - slope[1:])
    order = {"lower_bound": 0, "upper_bound": 0, "monotone": 1, "slope": 1, "butterfly": 2}
    # Same ordering as the OCaml checker: bounds per strike, then pairs, then triples.
    return sorted(out, key=lambda v: (order[v["kind"]], v["strike"], v["kind"] != "lower_bound"))


def check_static_arbitrage(expiries: list[Expiry], tol: float = 1e-8) -> list[dict]:
    idx = sorted(range(len(expiries)), key=lambda i: expiries[i].t)
    out: list[dict] = []
    for i in idx:
        out += _per_expiry(i, expiries[i], tol)
    for a_i, b_i in zip(idx, idx[1:], strict=False):
        a, b = expiries[a_i], expiries[b_i]
        if not b.t > a.t:
            continue
        ka, ca = np.asarray(a.strikes) / a.fwd, np.asarray(a.calls) / (a.df * a.fwd)
        kb, cb = np.asarray(b.strikes) / b.fwd, np.asarray(b.calls) / (b.df * b.fwd)
        inside = (ka >= kb[0]) & (ka <= kb[-1])
        later = np.interp(ka[inside], kb, cb)
        for s, amt in zip(np.asarray(a.strikes)[inside], ca[inside] - later, strict=True):
            if amt > tol:
                out.append(
                    {"kind": "calendar", "expiry": b_i, "strike": float(s), "amount": float(amt)}
                )
    return out
