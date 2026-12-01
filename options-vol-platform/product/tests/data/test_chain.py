from datetime import UTC, datetime

import numpy as np
import pytest

from volplatform.data import collect, save_snapshot
from volplatform.data.chain import build_chain
from volplatform.data.store import list_snapshots, load_snapshot
from volplatform.data.synthetic import synthetic_snapshot
from volplatform.models import HestonParams

P = HestonParams(v0=0.03, kappa=2.5, theta=0.04, xi=0.6, rho=-0.7)


def test_parity_recovers_forward_and_discount():
    snap = synthetic_snapshot(P, r=0.04, q=0.013)
    chain, infos = build_chain(snap)
    assert {i.fwd_source for i in infos} == {"parity", "parity_fwd"}
    for i in infos:
        if i.fwd_source == "parity":  # 30 days or more: DF itself is estimated
            assert i.df == pytest.approx(np.exp(-0.04 * i.T), abs=2e-4)
        assert i.fwd == pytest.approx(5000 * np.exp((0.04 - 0.013) * i.T), rel=2e-4)


def test_chain_is_otm_with_finite_ivs():
    chain, _ = build_chain(synthetic_snapshot(P))
    assert not chain.empty
    calls, puts = chain[chain.option_type == "call"], chain[chain.option_type == "put"]
    assert (calls.strike >= calls.fwd).all() and (puts.strike < puts.fwd).all()
    assert chain["iv"].notna().mean() > 0.95
    assert chain["iv"].dropna().between(0.05, 1.0).all()


def test_unusable_quotes_are_excluded():
    snap = synthetic_snapshot(P)
    snap.loc[:20, "flags"] = "zero_bid"
    chain, _ = build_chain(snap)
    assert not chain["flags"].str.contains("zero_bid").any()


def test_falls_back_without_pairs():
    snap = synthetic_snapshot(P)
    snap = snap[snap.option_type == "call"]  # no puts -> no parity pairs
    _, infos = build_chain(snap, fallback_rate=0.05)
    assert all(i.fwd_source == "fallback" for i in infos)


def test_store_round_trip(tmp_path):
    now = datetime(2026, 11, 27, 18, 0, tzinfo=UTC)
    snap = synthetic_snapshot(P, underlying="SYN")
    raw = snap.rename(columns={"last": "lastPrice", "open_interest": "openInterest",
                               "yf_implied_vol": "impliedVolatility",
                               "last_trade_ts": "lastTradeDate"})  # fmt: skip
    save_snapshot(collect("SYN", lambda u: (5000.0, raw), now), tmp_path)
    listing = list_snapshots(tmp_path)
    assert list(listing["underlying"]) == ["SYN"] and listing["rows"].iloc[0] == len(snap)
    back = load_snapshot("SYN", root=tmp_path)
    assert len(back) == len(snap)
    with pytest.raises(FileNotFoundError):
        load_snapshot("NOPE", root=tmp_path)


def test_bad_quotes_do_not_move_the_forward():
    _, good = build_chain(synthetic_snapshot(P, seed=3))
    _, bad = build_chain(synthetic_snapshot(P, bad_quotes=12, seed=3))
    for a, b in zip(good, bad, strict=True):
        assert b.fwd == pytest.approx(a.fwd, abs=0.01)
        assert b.df == pytest.approx(a.df, abs=1e-5)
