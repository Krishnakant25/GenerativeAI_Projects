"""Daily option-chain snapshot collector.

Free data has no history for option chains, so we build our own: one snapshot a day,
stored as Parquet under VOLPLATFORM_DATA_DIR, partitioned by underlying and date.

Failure rules (Review Focus 5):
- empty chain or a vendor schema change -> raise; nothing is written
- bad quotes (zero bid, bid > ask, stale, no vendor IV) -> kept, flagged
- the Parquet write goes to a temp file and is renamed into place, so a crash mid-write
  never leaves a half file that a reader would trust
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from volplatform.data.schema import SNAPSHOT_COLUMNS, STALE_AFTER_DAYS, YF_RENAME

log = logging.getLogger("volplatform.collector")

# fetch(underlying) -> (spot, raw chain). The raw chain has yfinance's columns plus
# "expiry" and "option_type".
FetchFn = Callable[[str], tuple[float, pd.DataFrame]]

DEFAULT_DATA_DIR = r"D:\options-vol-data"


def data_root() -> Path:
    return Path(os.environ.get("VOLPLATFORM_DATA_DIR", DEFAULT_DATA_DIR))


def _flags(df: pd.DataFrame, now: datetime) -> pd.Series:
    stale_cutoff = pd.Timestamp(now) - pd.Timedelta(days=STALE_AFTER_DAYS)
    checks = {
        "zero_bid": df["bid"].fillna(0) <= 0,
        "crossed": (df["ask"] > 0) & (df["bid"] > df["ask"]),
        "stale": df["last_trade_ts"].isna() | (df["last_trade_ts"] < stale_cutoff),
        # yfinance reports 1e-5 as a placeholder when it has no IV
        "missing_iv": df["yf_implied_vol"].isna() | (df["yf_implied_vol"] <= 1e-4),
    }
    names = np.array(list(checks))
    mat = np.column_stack([v.to_numpy(bool) for v in checks.values()])
    return pd.Series([",".join(names[row]) for row in mat], index=df.index, dtype=str)


def collect(underlying: str, fetch: FetchFn, now: datetime) -> pd.DataFrame:
    """Fetch one chain and normalise it to SNAPSHOT_COLUMNS, flagging bad quotes."""
    spot, raw = fetch(underlying)
    if raw is None or raw.empty:
        raise ValueError(f"empty chain for {underlying}")
    required = [*YF_RENAME, "expiry", "option_type"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise KeyError(f"vendor schema changed for {underlying}: missing {missing}")
    if not (np.isfinite(spot) and spot > 0):
        raise ValueError(f"bad spot {spot!r} for {underlying}")

    df = raw[required].rename(columns=YF_RENAME).copy()
    now_utc = now.astimezone(UTC) if now.tzinfo else now.replace(tzinfo=UTC)
    df["snapshot_ts"] = pd.Timestamp(now_utc)
    df["underlying"] = underlying
    df["spot"] = float(spot)
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    ts = pd.to_datetime(df["last_trade_ts"], utc=True, errors="coerce")
    df["last_trade_ts"] = ts
    for col in ("strike", "bid", "ask", "last", "volume", "open_interest", "yf_implied_vol"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["option_type"] = df["option_type"].astype(str)
    df["flags"] = _flags(df, now_utc)
    return df[list(SNAPSHOT_COLUMNS)].reset_index(drop=True)


def save_snapshot(df: pd.DataFrame, root: Path) -> Path:
    """Write root/underlying=<U>/date=<YYYY-MM-DD>/snapshot_<HHMMSS>.parquet atomically."""
    ts = pd.Timestamp(df["snapshot_ts"].iloc[0])
    underlying = str(df["underlying"].iloc[0])
    folder = Path(root) / f"underlying={underlying}" / f"date={ts:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"snapshot_{ts:%H%M%S}.parquet"
    tmp = final.with_suffix(".parquet.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return final


def yfinance_fetch(underlying: str) -> tuple[float, pd.DataFrame]:
    """Real network fetch of every listed expiry from Yahoo Finance."""
    import yfinance as yf

    tk = yf.Ticker(underlying)
    hist = tk.history(period="5d")
    if hist.empty:
        raise ValueError(f"no spot history for {underlying}")
    spot = float(hist["Close"].iloc[-1])
    frames = []
    for expiry in tk.options:
        chain = tk.option_chain(expiry)
        for kind, part in (("call", chain.calls), ("put", chain.puts)):
            if part is not None and not part.empty:
                frames.append(part.assign(expiry=expiry, option_type=kind))
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return spot, raw
