"""Turn a raw snapshot into a model-ready option chain.

Steps per expiry:
1. Time to expiry T in years (ACT/365) from the snapshot time to expiry at 20:00 UTC
   (16:00 New York). ^SPX monthlies settle on the morning print; that ~6.5 h difference is
   a known, documented approximation.
2. Mid = (bid + ask) / 2 from usable quotes only (no zero bid, not crossed).
3. Implied forward F and discount factor DF from put-call parity, which needs no rate data:
       C(K) - P(K) = DF * F - DF * K
   so a weighted line fit of (C - P) against K across near-the-money strikes gives
   slope = -DF and intercept = DF * F. If too few clean pairs exist, fall back to the
   supplied rate and zero dividends, and say so in `fwd_source`.
4. Keep out-of-the-money quotes (puts below F, calls above F): they are the liquid side,
   and their price is all time value, so their implied vol is well conditioned.
5. Implied vol of each mid (Rust batch solver when available).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import siegelslopes

from volplatform.vol import implied_vol_vec

EXPIRY_HOUR_UTC = 20
MIN_T = 2.0 / 365.0  # under two days the surface is dominated by microstructure noise
UNUSABLE = ("zero_bid", "crossed")
# Rates implied by parity are trusted only from 30 days and inside a plausible range.
MIN_T_FOR_RATE = 30.0 / 365.0
MIN_RATE, MAX_RATE = -0.01, 0.15


@dataclass(frozen=True)
class ExpiryInfo:
    expiry: object
    T: float
    fwd: float
    df: float
    fwd_source: str  # "parity" (F and DF), "parity_fwd" (F only; DF from rate), "fallback"
    n_pairs: int


def _usable(df: pd.DataFrame) -> pd.Series:
    bad = pd.Series(False, index=df.index)
    for f in UNUSABLE:
        bad |= df["flags"].str.contains(f, regex=False)
    return ~bad & (df["ask"] > 0)


def implied_forward(
    calls: pd.DataFrame, puts: pd.DataFrame, spot: float, T: float, fallback_rate: float
) -> tuple[float, float, str, int]:
    """(F, DF, source, n_pairs) from put-call parity on matching strikes."""
    m = calls[["strike", "mid", "spread"]].merge(
        puts[["strike", "mid", "spread"]], on="strike", suffixes=("_c", "_p")
    )
    m = m[(m["strike"] > 0.85 * spot) & (m["strike"] < 1.15 * spot)]
    if len(m) >= 3:
        y = (m["mid_c"] - m["mid_p"]).to_numpy()
        k = m["strike"].to_numpy()
        w = np.sqrt(1.0 / np.maximum(m["spread_c"] + m["spread_p"], 1e-6).to_numpy())
        # Robust: a bad quote must not move the forward, because the forward shifts every
        # implied vol in the expiry. Siegel's repeated-median line tolerates up to 50% bad
        # pairs; pairs within max(3 MAD, one spread) of it are inliers, refit by weighted LSQ.
        slope, intercept = siegelslopes(y, k)
        res = y - (slope * k + intercept)
        mad = 1.4826 * np.median(np.abs(res - np.median(res)))
        spread = (m["spread_c"] + m["spread_p"]).to_numpy()
        keep = np.abs(res) <= np.maximum(3 * mad, spread)
        if keep.sum() >= 3:
            slope, intercept = np.polyfit(k[keep], y[keep], 1, w=w[keep])
        df = -slope
        r_impl = -np.log(df) / T if df > 0 else np.inf
        if T >= MIN_T_FOR_RATE and MIN_RATE <= r_impl <= MAX_RATE:
            return intercept / df, df, "parity", int(keep.sum())
        # Short expiries: the slope's noise (~±0.005) divided by a tiny T gives absurd rates
        # (seen on real SPY: -41% at 5 days). Fix DF from the rate and estimate only F:
        # C - P = DF (F - K)  =>  F = K + (C - P) / DF, averaged over the inlier pairs.
        df = float(np.exp(-fallback_rate * T))
        fwd = float(np.average(k[keep] + y[keep] / df, weights=w[keep]))
        return fwd, df, "parity_fwd", int(keep.sum())
    df = float(np.exp(-fallback_rate * T))
    return spot / df, df, "fallback", int(len(m))


def build_chain(
    snapshot: pd.DataFrame, fallback_rate: float = 0.04, min_T: float = MIN_T
) -> tuple[pd.DataFrame, list[ExpiryInfo]]:
    """Model-ready OTM chain and per-expiry forward info from one snapshot."""
    snap = snapshot.copy()
    ts = pd.Timestamp(snap["snapshot_ts"].iloc[0])
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    spot = float(snap["spot"].iloc[0])
    exp_ts = pd.to_datetime(snap["expiry"]).dt.tz_localize("UTC") + pd.Timedelta(
        hours=EXPIRY_HOUR_UTC
    )
    snap["T"] = (exp_ts - ts).dt.total_seconds() / (365.0 * 86400.0)
    snap = snap[_usable(snap) & (snap["T"] >= min_T)].copy()
    snap["mid"] = 0.5 * (snap["bid"] + snap["ask"])
    snap["spread"] = snap["ask"] - snap["bid"]

    rows, infos = [], []
    for expiry, g in snap.groupby("expiry", sort=True):
        T = float(g["T"].iloc[0])
        calls, puts = g[g["option_type"] == "call"], g[g["option_type"] == "put"]
        F, DF, src, n = implied_forward(calls, puts, spot, T, fallback_rate)
        infos.append(ExpiryInfo(expiry, T, F, DF, src, n))
        otm = pd.concat([puts[puts["strike"] < F], calls[calls["strike"] >= F]])
        if otm.empty:
            continue
        r = -np.log(DF) / T
        q = r - np.log(F / spot) / T  # implied dividend yield, so S e^{(r-q)T} = F
        otm = otm.assign(fwd=F, df=DF, r=r, q=q, fwd_source=src)
        rows.append(otm)
    if not rows:
        return pd.DataFrame(), infos
    chain = pd.concat(rows, ignore_index=True)

    iv = np.full(len(chain), np.nan)
    for kind in ("call", "put"):
        sel = (chain["option_type"] == kind).to_numpy()
        if sel.any():
            c = chain[sel]
            iv[sel] = implied_vol_vec(
                c["mid"], spot, c["strike"], c["T"], c["r"], c["q"], kind, tol=1e-8
            )
    chain["iv"] = iv
    chain["k"] = np.log(chain["strike"] / chain["fwd"])  # log-moneyness
    chain["spot"] = spot
    cols = ["expiry", "T", "strike", "k", "option_type", "bid", "ask", "mid", "spread",
            "iv", "fwd", "df", "r", "q", "spot", "fwd_source", "flags"]  # fmt: skip
    return chain[cols].reset_index(drop=True), infos
