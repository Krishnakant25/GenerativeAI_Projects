"""`volplatform-service` command: run the API, run the scheduler, or verify the audit log.

volplatform-service serve [--host 127.0.0.1] [--port 8000]
volplatform-service schedule --at 21:30 --underlyings ^SPX SPY [--once]
volplatform-service verify-audit
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta

log = logging.getLogger("volplatform.scheduler")


def next_run(now: datetime, at: str) -> datetime:
    """Next local time-of-day `at` ("HH:MM") strictly after `now`."""
    hh, mm = (int(x) for x in at.split(":"))
    if not (0 <= hh < 24 and 0 <= mm < 60):
        raise ValueError(f"bad time {at!r}")
    candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return candidate if candidate > now else candidate + timedelta(days=1)


def daily_cycle(platform, underlyings: list[str]) -> dict:
    """Collect, then refit every underlying's surface. Runs through the audited entry point."""
    out = {"collect": None, "surfaces": {}}
    try:
        out["collect"] = platform.execute("data.collect", {"underlyings": underlyings},
                                          "scheduler")  # fmt: skip
    except Exception as e:
        out["collect"] = f"failed: {e}"
    for u in underlyings:
        try:
            out["surfaces"][u] = platform.execute("surface.fit", {"underlying": u}, "scheduler")
        except Exception as e:
            out["surfaces"][u] = f"failed: {e}"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="volplatform-service")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    c = sub.add_parser("schedule")
    c.add_argument("--at", default="21:30", help="local time of day, HH:MM")
    c.add_argument("--underlyings", nargs="+", default=["^SPX", "SPY"])
    c.add_argument("--once", action="store_true", help="run one cycle now and exit")
    sub.add_parser("verify-audit")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.cmd == "serve":
        import uvicorn

        from volplatform.service.app import create_app

        uvicorn.run(create_app(), host=a.host, port=a.port)
        return 0

    from volplatform.service.operations import Platform
    from volplatform.service.settings import Settings

    platform = Platform(Settings.from_env())
    try:
        if a.cmd == "verify-audit":
            res = platform.audit.verify()
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
        while True:
            if not a.once:
                when = next_run(datetime.now(), a.at)
                log.info("next cycle at %s", when.isoformat(timespec="minutes"))
                time.sleep(max(0.0, (when - datetime.now()).total_seconds()))
            log.info("cycle result: %s", json.dumps(daily_cycle(platform, a.underlyings),
                                                    default=str)[:2000])  # fmt: skip
            if a.once:
                return 0
    finally:
        platform.close()


if __name__ == "__main__":
    raise SystemExit(main())
