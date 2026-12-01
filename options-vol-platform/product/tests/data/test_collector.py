from datetime import UTC, datetime

import pandas as pd
import pytest

from volplatform.data import SNAPSHOT_COLUMNS, collect, save_snapshot
from volplatform.data.cli import main

NOW = datetime(2026, 11, 27, 21, 30, tzinfo=UTC)


def _raw(**over):
    rows = [
        dict(strike=100.0, bid=5.0, ask=5.2, lastPrice=5.1, volume=10, openInterest=200,
             impliedVolatility=0.2, lastTradeDate="2026-11-27 20:00:00+00:00",
             expiry="2026-12-18", option_type="call"),
        dict(strike=150.0, bid=0.0, ask=0.05, lastPrice=0.01, volume=0, openInterest=3,
             impliedVolatility=1e-5, lastTradeDate="2026-10-01 15:00:00+00:00",
             expiry="2026-12-18", option_type="call"),
        dict(strike=90.0, bid=2.5, ask=2.0, lastPrice=2.2, volume=5, openInterest=50,
             impliedVolatility=0.25, lastTradeDate="2026-11-27 19:00:00+00:00",
             expiry="2026-12-18", option_type="put"),
    ]  # fmt: skip
    df = pd.DataFrame(rows)
    for k, v in over.items():
        df[k] = v
    return df


def fake(u):
    return 100.0, _raw()


def test_normalises_to_schema():
    df = collect("^SPX", fake, NOW)
    assert tuple(df.columns) == SNAPSHOT_COLUMNS
    assert len(df) == 3
    assert (df["underlying"] == "^SPX").all() and (df["spot"] == 100.0).all()


def test_flags_bad_quotes_without_dropping():  # Review Focus 5
    df = collect("^SPX", fake, NOW)
    assert df.loc[0, "flags"] == ""
    assert set(df.loc[1, "flags"].split(",")) == {"zero_bid", "stale", "missing_iv"}
    assert df.loc[2, "flags"] == "crossed"


def test_empty_chain_raises():  # Review Focus 5
    with pytest.raises(ValueError, match="empty chain"):
        collect("^SPX", lambda u: (100.0, pd.DataFrame()), NOW)


def test_schema_change_raises():  # Review Focus 5
    with pytest.raises(KeyError):
        collect("^SPX", lambda u: (100.0, _raw().drop(columns=["strike"])), NOW)


def test_save_round_trip_and_partitioning(tmp_path):
    path = save_snapshot(collect("^SPX", fake, NOW), tmp_path)
    assert path.relative_to(tmp_path).as_posix() == (
        "underlying=^SPX/date=2026-11-27/snapshot_213000.parquet"
    )
    back = pd.read_parquet(path)
    assert tuple(back.columns) == SNAPSHOT_COLUMNS and len(back) == 3


def test_save_is_atomic(tmp_path, monkeypatch):  # Review Focus 5
    def boom(self, *a, **k):
        with open(a[0], "wb") as fh:
            fh.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError):
        save_snapshot(collect("^SPX", fake, NOW), tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_cli_exits_nonzero_when_a_fetch_fails(tmp_path):
    def fetch(u):
        if u == "SPY":
            raise ConnectionError("network down")
        return fake(u)

    code = main(["--underlyings", "^SPX", "SPY"], fetch=fetch, root=tmp_path, now=NOW)
    assert code == 1
    assert list(tmp_path.rglob("underlying=^SPX/*/*.parquet"))
    assert not list(tmp_path.rglob("underlying=SPY*"))
    assert "failed SPY" in (tmp_path / "collector.log").read_text()
