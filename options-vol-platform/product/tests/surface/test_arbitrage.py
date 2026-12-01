import numpy as np
import pytest

from volplatform.contracts import arb_check_ocaml
from volplatform.models import HestonParams, heston_price
from volplatform.pricing import bs_price
from volplatform.surface import Expiry, check_static_arbitrage

R, Q, S = 0.03, 0.01, 100.0


def surface(pricer, ts=(0.25, 0.5, 1.0)):
    ks = np.linspace(70, 130, 13)
    return [
        Expiry(t, np.exp(-R * t), S * np.exp((R - Q) * t), ks, np.asarray(pricer(ks, t)))
        for t in ts
    ]


def bs_surface():
    return surface(lambda k, t: bs_price(S, k, t, R, Q, 0.2, "call"))


def test_black_scholes_surface_is_clean():
    assert check_static_arbitrage(bs_surface()) == []


def test_heston_surface_is_clean():
    p = HestonParams(0.04, 2.0, 0.04, 0.5, -0.7)
    assert (
        check_static_arbitrage(surface(lambda k, t: heston_price(S, k, t, R, Q, p, "call"))) == []
    )


def test_detects_butterfly_and_calendar():
    es = bs_surface()
    bumped = es[1].calls.copy()
    bumped[6] += 0.5  # middle strike too expensive -> negative-cost butterfly
    es[1] = Expiry(es[1].t, es[1].df, es[1].fwd, es[1].strikes, bumped)
    es[2] = Expiry(es[2].t, es[2].df, es[2].fwd, es[2].strikes, es[2].calls * 0.6)
    kinds = {v["kind"] for v in check_static_arbitrage(es)}
    assert {"butterfly", "calendar"} <= kinds


@pytest.mark.ocaml
def test_ocaml_checker_agrees_with_python():
    rng = np.random.default_rng(0)
    for _ in range(20):
        es = bs_surface()
        es = [
            Expiry(e.t, e.df, e.fwd, e.strikes, e.calls + rng.normal(0, 0.05, e.calls.shape))
            for e in es
        ]
        py = check_static_arbitrage(es, tol=1e-6)
        ml = arb_check_ocaml([e.as_dict() for e in es], tol=1e-6)
        key = lambda v: (v["kind"], v["expiry"], round(v["strike"], 9))  # noqa: E731
        assert sorted(map(key, py)) == sorted(map(key, ml))
        amounts = {key(v): v["amount"] for v in py}
        for v in ml:
            assert v["amount"] == pytest.approx(amounts[key(v)], abs=1e-9)
