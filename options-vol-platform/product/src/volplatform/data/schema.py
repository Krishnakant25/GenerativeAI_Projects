"""Snapshot schema for raw option-chain quotes.

Raw quotes are stored as received and flagged, never cleaned or dropped on the way in:
cleaning is a modelling decision (P7), and a dropped row cannot be audited later.
"""

from __future__ import annotations

SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "snapshot_ts",  # UTC time the snapshot was taken
    "underlying",  # e.g. "^SPX"
    "spot",  # underlying price at snapshot time
    "expiry",  # option expiry date
    "strike",
    "option_type",  # "call" | "put"
    "bid",
    "ask",
    "last",  # last traded price (may be stale)
    "volume",  # contracts traded today
    "open_interest",  # contracts outstanding
    "yf_implied_vol",  # vendor IV, kept only for comparison with ours
    "last_trade_ts",  # UTC time of the last trade
    "flags",  # comma-joined quality flags, "" if clean
)

FLAGS = ("zero_bid", "crossed", "stale", "missing_iv")

# yfinance column -> our column
YF_RENAME = {
    "strike": "strike",
    "bid": "bid",
    "ask": "ask",
    "lastPrice": "last",
    "volume": "volume",
    "openInterest": "open_interest",
    "impliedVolatility": "yf_implied_vol",
    "lastTradeDate": "last_trade_ts",
}

STALE_AFTER_DAYS = 3  # covers a weekend; older last trades are flagged "stale"
