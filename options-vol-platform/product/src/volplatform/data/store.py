"""Query layer over the snapshot store (Hive-partitioned Parquet, read with DuckDB).

DuckDB reads the Parquet files in place: no database to load or keep in sync, and
`underlying=` / `date=` folders become filterable columns.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from volplatform.data.collector import data_root
from volplatform.data.schema import SNAPSHOT_COLUMNS


def _glob(root: Path) -> str:
    return (Path(root) / "underlying=*" / "date=*" / "*.parquet").as_posix()


def list_snapshots(root: Path | None = None) -> pd.DataFrame:
    """One row per snapshot: underlying, snapshot_ts, rows, flagged share."""
    root = Path(root) if root else data_root()
    if not any(Path(root).glob("underlying=*/date=*/*.parquet")):
        return pd.DataFrame(columns=["underlying", "snapshot_ts", "rows", "flagged_share"])
    q = f"""
        SELECT underlying, snapshot_ts, count(*) AS rows,
               avg(CASE WHEN flags <> '' THEN 1 ELSE 0 END) AS flagged_share
        FROM read_parquet('{_glob(root)}', hive_partitioning = false)
        GROUP BY underlying, snapshot_ts ORDER BY underlying, snapshot_ts
    """
    with duckdb.connect() as con:  # per call: the default connection is not thread-safe
        return con.execute(q).df()


def load_snapshot(
    underlying: str, snapshot_ts: pd.Timestamp | None = None, root: Path | None = None
) -> pd.DataFrame:
    """Rows of one snapshot (the latest for `underlying` if `snapshot_ts` is None)."""
    root = Path(root) if root else data_root()
    snaps = list_snapshots(root)
    snaps = snaps[snaps["underlying"] == underlying]
    if snaps.empty:
        raise FileNotFoundError(f"no snapshots for {underlying} under {root}")
    ts = pd.Timestamp(snapshot_ts) if snapshot_ts is not None else snaps["snapshot_ts"].max()
    cols = ", ".join(SNAPSHOT_COLUMNS)
    q = f"""
        SELECT {cols} FROM read_parquet('{_glob(root)}', hive_partitioning = false)
        WHERE underlying = $u AND snapshot_ts = $ts
        ORDER BY expiry, option_type, strike
    """
    with duckdb.connect() as con:
        df = con.execute(q, {"u": underlying, "ts": ts}).df()
    if df.empty:
        raise FileNotFoundError(f"no snapshot {ts} for {underlying}")
    return df
