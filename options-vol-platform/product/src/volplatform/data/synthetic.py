"""Synthetic option-chain snapshots with a known answer.

Generated from a Heston surface, with bid/ask spreads, noise and optional bad quotes, in
exactly the collector's schema. Calibration and surface tests use these, so their pass
criteria never depend on how much real history has accumulated (spec section 7).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from volplatform.data.schema import SNAPSHOT_COLUMNS
from volplatform.models.heston import HestonParams, heston_price


def synthetic_snapshot(
    params: HestonParams,
    spot: float = 5000.0,
    r: float = 0.04,
    q: float = 0.013,
    expiry_days: tuple[int, ...] = (14, 30, 60, 91, 182, 365),
    moneyness: np.ndarray | None = None,
    now: datetime = datetime(2026, 11, 27, 18, 0),
    rel_spread: float = 0.02,
    noise: float = 0.0,
    bad_quotes: int = 0,
    underlying: str = "SYN",
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m = np.linspace(0.7, 1.3, 25) if moneyness is None else moneyness
    rows = []
    for d in expiry_days:
        expiry = (now + timedelta(days=d)).date()
        # Same convention as build_chain: expiry at 20:00 UTC.
        T = (datetime.combine(expiry, datetime.min.time()) + timedelta(hours=20)) - now
        T = T.total_seconds() / (365 * 86400)
        K = np.round(spot * m / 5) * 5
        for kind in ("call", "put"):
            mid = np.asarray(heston_price(spot, K, T, r, q, params, kind), float)
            mid = mid * (1 + noise * rng.standard_normal(len(K)))
            half = np.maximum(rel_spread * mid, 0.05) / 2
            for k, mid_i, h in zip(K, mid, half, strict=True):
                if mid_i <= 0.05:
                    continue
                rows.append(dict(
                    snapshot_ts=pd.Timestamp(now, tz="UTC"), underlying=underlying, spot=spot,
                    expiry=expiry, strike=float(k), option_type=kind,
                    bid=round(mid_i - h, 2), ask=round(mid_i + h, 2), last=round(mid_i, 2),
                    volume=100.0, open_interest=1000.0, yf_implied_vol=0.2,
                    last_trade_ts=pd.Timestamp(now, tz="UTC"), flags="",
                ))  # fmt: skip
    df = pd.DataFrame(rows)[list(SNAPSHOT_COLUMNS)]
    if bad_quotes:
        idx = rng.choice(len(df), bad_quotes, replace=False)
        # Gross outliers that pass the flag checks: real feeds produce these (stale marks).
        df.loc[idx, ["bid", "ask"]] = df.loc[idx, ["bid", "ask"]].to_numpy() * rng.choice(
            [0.5, 1.8], size=(bad_quotes, 1)
        )
    return df
