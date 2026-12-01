import pytest

from volplatform.data import SNAPSHOT_COLUMNS, collect, yfinance_fetch


@pytest.mark.network
@pytest.mark.parametrize("underlying", ["^SPX", "SPY"])
def test_live_fetch(underlying):
    from datetime import UTC, datetime

    df = collect(underlying, yfinance_fetch, datetime.now(UTC))
    assert tuple(df.columns) == SNAPSHOT_COLUMNS
    assert len(df) > 100
