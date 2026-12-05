"""API contract tests: every check goes through the real HTTP layer (FastAPI TestClient)."""

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from volplatform.contracts import payoff_binary  # noqa: E402
from volplatform.pricing import bs_price  # noqa: E402
from volplatform.service.app import create_app  # noqa: E402
from volplatform.service.cli import daily_cycle, next_run  # noqa: E402
from volplatform.service.operations import OPERATIONS, Platform  # noqa: E402
from volplatform.service.settings import Settings, parse_api_keys  # noqa: E402

KEY = "desk-secret-0123456789"


def fake_fetch(underlying):
    rows = [
        dict(strike=k, bid=1.0, ask=1.1, lastPrice=1.05, volume=1, openInterest=1,
             impliedVolatility=0.2, lastTradeDate="2026-12-01 15:00:00+00:00",
             expiry="2027-01-15", option_type=t)
        for k in (90.0, 100.0, 110.0) for t in ("call", "put")
    ]  # fmt: skip
    return 100.0, pd.DataFrame(rows)


def settings(tmp_path, **kw) -> Settings:
    base = dict(data_dir=tmp_path / "data", state_dir=tmp_path / "state",
                model_dir=tmp_path / "models", fetch=fake_fetch)  # fmt: skip
    return Settings(**(base | kw))


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as c:
        yield c


def op(c, name, payload=None, **kw):
    return c.post(f"/api/v1/ops/{name}", json=payload or {}, **kw)


def wait_job(c, resp, timeout=120):
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["id"]
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/v1/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} still {j['status']}")


FLAT = {"spot": 100.0, "vol": 0.2, "r": 0.03, "q": 0.0}
BOOK = [
    {"kind": "call", "qty": 10, "strike": 100, "expiry": 0.25},
    {"kind": "put", "qty": -5, "strike": 90, "expiry": 0.5},
    {"kind": "stock", "qty": -4},
]


# ---------- contract basics ----------


def test_health_and_operation_catalogue(client):
    assert client.get("/health").json()["status"] == "ok"
    ops = client.get("/api/v1/operations").json()
    assert {o["name"] for o in ops} == set(OPERATIONS)
    price = next(o for o in ops if o["name"] == "price.bs")
    assert set(price["input_schema"]["required"]) >= {"spot", "strike", "T", "sigma"}


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert client.head("/").status_code == 200  # uptime monitors probe with HEAD


def test_price_matches_library(client):
    r = op(client, "price.bs", {"spot": 100, "strike": 100, "T": 1, "r": 0.05, "sigma": 0.2,
                                "option_type": "call"})  # fmt: skip
    assert r.status_code == 200
    assert r.json()["price"] == pytest.approx(bs_price(100, 100, 1, 0.05, 0, 0.2, "call"))
    assert r.json()["delta"] == pytest.approx(0.636831, abs=1e-6)


def test_implied_vol_round_trip_and_explained_nan(client):
    ok = op(client, "vol.implied", {"price": 10.450583572, "spot": 100, "strike": 100, "T": 1,
                                    "r": 0.05, "option_type": "call"}).json()  # fmt: skip
    assert ok["implied_vol"] == pytest.approx(0.2, abs=1e-7)
    bad = op(client, "vol.implied", {"price": 200, "spot": 100, "strike": 100, "T": 1,
                                     "option_type": "call"}).json()  # fmt: skip
    assert bad["implied_vol"] is None and "bounds" in bad["reason"]


@pytest.mark.parametrize(
    "payload",
    [
        {"spot": -1, "strike": 100, "T": 1, "sigma": 0.2, "option_type": "call"},
        {"spot": 100, "strike": 100, "T": 1, "sigma": 0.2, "option_type": "straddle"},
        {"spot": 100, "strike": 100, "T": 1, "sigma": 0.2, "option_type": "call", "sigmaa": 1},
        {"spot": 100, "strike": 100, "T": 1, "option_type": "call"},
    ],
)
def test_invalid_input_is_rejected_and_audited(client, payload):
    r = op(client, "price.bs", payload)
    assert r.status_code == 422
    # audit.tail reads the log before its own call is recorded: [0] is the rejected call
    last = op(client, "audit.tail", {"limit": 1}).json()["records"][0]
    assert last["operation"] == "price.bs" and last["status"] == "rejected"


def test_unknown_operation_is_404(client):
    assert op(client, "price.magic").status_code == 404


# ---------- audit log ----------


def test_audit_chain_records_and_detects_tampering(client, tmp_path):
    for s in (0.1, 0.2, 0.3):
        op(client, "price.bs", {"spot": 100, "strike": 100, "T": 1, "sigma": s,
                                "option_type": "put"})  # fmt: skip
    v = op(client, "audit.verify").json()
    assert v["ok"] and v["records"] >= 3
    con = sqlite3.connect(tmp_path / "state" / "platform.sqlite3")
    con.execute("UPDATE audit SET actor = 'mallory' WHERE seq = 2")
    con.commit()
    con.close()
    v = op(client, "audit.verify").json()
    assert v == {**v, "ok": False, "first_bad_seq": 2}


def test_audit_chain_survives_concurrent_writers(client):
    def call(i):
        return op(client, "price.bs", {"spot": 100, "strike": 90 + i, "T": 1, "sigma": 0.2,
                                       "option_type": "call"}).status_code  # fmt: skip

    with ThreadPoolExecutor(8) as ex:
        assert set(ex.map(call, range(40))) == {200}
    v = op(client, "audit.verify").json()
    assert v["ok"] and v["records"] >= 40


# ---------- auth ----------


def test_api_keys_required_and_actor_audited(tmp_path):
    s = settings(tmp_path, api_keys=parse_api_keys(f"desk:{KEY}"))
    with TestClient(create_app(s)) as c:
        body = {"spot": 100, "strike": 100, "T": 1, "sigma": 0.2, "option_type": "call"}
        assert op(c, "price.bs", body).status_code == 401
        assert op(c, "price.bs", body, headers={"X-API-Key": "wrong" * 5}).status_code == 401
        h = {"X-API-Key": KEY}
        assert op(c, "price.bs", body, headers=h).status_code == 200
        assert op(c, "audit.tail", {"limit": 1}, headers=h).json()["records"][0]["actor"] == "desk"
        assert c.get("/health").status_code == 200  # liveness stays open


def test_without_keys_only_localhost_is_served(client):
    body = {"spot": 100, "strike": 100, "T": 1, "sigma": 0.2, "option_type": "call"}
    r = op(client, "price.bs", body, headers={"Host": "evil.example.com"})
    assert r.status_code == 403


def test_short_or_malformed_api_keys_are_refused():
    with pytest.raises(ValueError):
        parse_api_keys("desk:short")
    with pytest.raises(ValueError):
        parse_api_keys("no-separator-here-at-all")


# ---------- data, surfaces, model registry ----------


@pytest.fixture
def fitted(client):
    assert op(client, "data.demo", {"seed": 1}).status_code == 200
    job = wait_job(client, op(client, "surface.fit", {"underlying": "DEMO", "max_T": 1.1}))
    assert job["status"] == "succeeded", job["error"]
    return job["result"]


def test_surface_fit_registers_a_versioned_cached_model(client, fitted):
    assert fitted["version"] == 1 and fitted["active"] and not fitted["cached"]
    again = wait_job(client, op(client, "surface.fit", {"underlying": "DEMO", "max_T": 1.1}))
    assert again["result"]["cached"] and again["result"]["version"] == 1
    m = op(client, "models.get", {"kind": "surface", "name": "DEMO"}).json()
    q = m["payload"]["quality"]
    assert q["ssvi_arbitrage_free_by_construction"] and q["ssvi_rmse_volpts"] < 1.0
    assert len(m["payload"]["grid"]["iv"]) == len(m["payload"]["grid"]["T"])


def test_new_data_gives_new_version_and_rollback_works(client, fitted):
    op(client, "data.demo", {"seed": 2})
    v2 = wait_job(client, op(client, "surface.fit", {"underlying": "DEMO", "max_T": 1.1}))
    assert v2["result"]["version"] == 2
    book = {"market": {"underlying": "DEMO"}, "positions": BOOK}
    assert op(client, "risk.greeks", book).json()["market"]["surface"]["version"] == 2
    assert op(
        client, "models.promote", {"kind": "surface", "name": "DEMO", "version": 1}
    ).is_success
    assert op(client, "risk.greeks", book).json()["market"]["surface"]["version"] == 1
    assert op(client, "models.promote", {"kind": "surface", "name": "DEMO",
                                         "version": 9}).status_code == 404  # fmt: skip


def test_risk_on_a_fitted_surface(client, fitted):
    book = {"market": {"underlying": "DEMO"}, "positions": BOOK}
    g = op(client, "risk.greeks", book).json()
    legs, total = g["greeks"][:-1], g["greeks"][-1]
    assert total["delta"] == pytest.approx(sum(x["delta"] for x in legs))
    s = op(client, "risk.scenarios", book).json()
    pnl = np.array(s["pnl"])
    assert pnl.shape == (9, 5) and pnl[4, 2] == pytest.approx(0.0, abs=1e-9)


def test_calibration_job_on_demo_data(client, fitted):
    job = wait_job(client, op(client, "calibrate.heston",
                              {"underlying": "DEMO", "max_quotes": 60}), timeout=300)  # fmt: skip
    assert job["status"] == "succeeded", job["error"]
    r = job["result"]
    assert r["iv_rmse_volpts"] < 0.5 and r["params"]["rho"] == pytest.approx(-0.7, abs=0.15)


def test_job_failure_is_reported(client):
    job = wait_job(client, op(client, "surface.fit", {"underlying": "NOPE"}))
    assert job["status"] == "failed" and "no snapshots" in job["error"]


def test_risk_without_a_surface_is_404(client):
    r = op(client, "risk.greeks", {"market": {"underlying": "NOPE"}, "positions": BOOK})
    assert r.status_code == 404


def test_bad_underlying_names_cannot_escape_the_store(client):
    assert op(client, "surface.fit", {"underlying": "../../etc"}).status_code == 422


# ---------- risk on a flat market ----------


def test_var_and_attribution(client):
    var = op(client, "risk.var", {"market": FLAT, "positions": BOOK,
                                  "simulate": {"annual_vol": 0.2, "n": 500}}).json()  # fmt: skip
    assert var["expected_shortfall"] >= var["var"] > 0
    att = op(
        client,
        "risk.attribution",
        {"market": FLAT, "positions": BOOK, "spot_return": 0.01, "days": 1},
    ).json()["attribution"]
    parts = att["delta"] + att["gamma"] + att["vega"] + att["theta"] + att["unexplained"]
    assert parts == pytest.approx(att["actual"], abs=1e-9)


def test_var_needs_exactly_one_return_source(client):
    r = op(client, "risk.var", {"market": FLAT, "positions": BOOK})
    assert r.status_code == 422


# ---------- network gating and collection ----------


def test_collect_is_refused_when_air_gapped(tmp_path):
    with TestClient(create_app(settings(tmp_path, allow_network=False))) as c:
        job = wait_job(c, op(c, "data.collect", {"underlyings": ["SPY"]}))
        assert job["status"] == "failed" and "disabled" in job["error"]


def test_collect_stores_snapshots(client):
    job = wait_job(client, op(client, "data.collect", {"underlyings": ["SPY"]}))
    assert job["status"] == "succeeded"
    snaps = op(client, "data.snapshots").json()["snapshots"]
    assert [s["underlying"] for s in snaps] == ["SPY"]


@pytest.mark.skipif(payoff_binary() is None, reason="OCaml payoff binary not built")
def test_payoff_pricing_through_the_api(client):
    r = op(client, "price.payoff", {"payoff": "put(110)", "spot": 100, "T": 0.75, "r": 0.03,
                                    "q": 0.01, "sigma": 0.3}).json()  # fmt: skip
    assert r["price"] == pytest.approx(bs_price(100, 110, 0.75, 0.03, 0.01, 0.3, "put"), abs=1e-9)
    bad = op(client, "price.payoff", {"payoff": "S * call(100)", "spot": 100, "T": 1,
                                      "sigma": 0.2})  # fmt: skip
    assert bad.status_code == 400 and "piecewise-linear" in bad.json()["detail"]


# ---------- scheduler ----------


def test_next_run():
    assert next_run(datetime(2026, 12, 5, 10, 0), "21:30") == datetime(2026, 12, 5, 21, 30)
    assert next_run(datetime(2026, 12, 5, 21, 30), "21:30") == datetime(2026, 12, 6, 21, 30)
    with pytest.raises(ValueError):
        next_run(datetime(2026, 12, 5), "25:00")


def test_daily_cycle_collects_then_fits_and_is_audited(tmp_path):
    p = Platform(settings(tmp_path))
    try:
        out = daily_cycle(p, ["SPY"])
        assert out["collect"]["saved"][0]["underlying"] == "SPY"
        # 3 strikes on a fake chain is too thin to fit: reported, not raised
        assert "failed" in str(out["surfaces"]["SPY"])
        actors = {r["actor"] for r in p.audit.tail(10)}
        assert actors == {"scheduler"}
    finally:
        p.close()


def test_restart_marks_running_jobs_failed(tmp_path):
    p = Platform(settings(tmp_path))
    with p.db.connect() as con:
        con.execute("INSERT INTO jobs (id, operation, payload, actor, status, created) "
                    "VALUES ('x', 'surface.fit', '{}', 'a', 'running', 'now')")  # fmt: skip
    p.close()
    p2 = Platform(settings(tmp_path))
    try:
        assert p2.job("x")["status"] == "failed"
    finally:
        p2.close()
