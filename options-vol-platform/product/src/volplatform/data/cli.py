"""`collect_snapshot` command: one snapshot per underlying, exit 1 if any failed."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

from volplatform.data.collector import FetchFn, collect, data_root, save_snapshot, yfinance_fetch

log = logging.getLogger("volplatform.collector")


def main(
    argv: list[str] | None = None,
    fetch: FetchFn = yfinance_fetch,
    root: Path | None = None,
    now: datetime | None = None,
) -> int:
    ap = argparse.ArgumentParser(description="Save one option-chain snapshot per underlying.")
    ap.add_argument("--underlyings", nargs="+", default=["^SPX", "SPY"])
    args = ap.parse_args(argv)
    root = Path(root) if root else data_root()
    root.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(UTC)

    handler = logging.FileHandler(root / "collector.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    failed = []
    try:
        for u in args.underlyings:
            try:
                df = collect(u, fetch, now)
                path = save_snapshot(df, root)
                n_flagged = int((df["flags"] != "").sum())
                log.info("saved %s rows=%d flagged=%d -> %s", u, len(df), n_flagged, path)
            except Exception:
                log.exception("failed %s", u)
                failed.append(u)
    finally:
        log.removeHandler(handler)
        handler.close()
    return 1 if failed else 0
