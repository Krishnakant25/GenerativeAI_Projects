"""Price any piecewise-linear European payoff by static replication.

The payoff is written in the OCaml DSL (product/ocaml), e.g.
    "call(95) - 2*call(100) + call(105)"     butterfly
    "min(max(S, 90), 120)"                    collar on the stock
The OCaml compiler type-checks it (rejecting non-linear payoffs such as S * call(100)) and
returns an exact replication

    payoff(S_T) = cash + units * S_T + sum_i w_i * max(S_T - K_i, 0)

so its price under ANY model is

    cash * e^{-rT} + units * S e^{-qT} + sum_i w_i * C_model(K_i).

The first two terms are model-free; only the calls need a model (Black-Scholes, Heston...).
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from volplatform.models.heston import HestonParams, heston_price
from volplatform.pricing.black_scholes import bs_price

_DEFAULT_BIN = Path(__file__).resolve().parents[2] / "ocaml" / "_build" / "default" / "bin"


class PayoffError(ValueError):
    """The payoff failed to parse or type-check."""


@dataclass(frozen=True)
class Replication:
    cash: float
    units: float
    calls: tuple[tuple[float, float], ...]  # (strike, weight)
    breakpoints: tuple[tuple[float, float], ...]
    tail_slope: float

    def payoff(self, s_t) -> np.ndarray:
        """Evaluate the payoff at terminal prices (used to cross-check by Monte Carlo)."""
        s_t = np.asarray(s_t, dtype=float)
        out = self.cash + self.units * s_t
        for k, w in self.calls:
            out = out + w * np.maximum(s_t - k, 0.0)
        return out


def payoff_binary() -> Path | None:
    env = os.environ.get("VOLPLATFORM_PAYOFF_BIN")
    if env:
        return Path(env)
    for name in ("main.exe", "main"):
        p = _DEFAULT_BIN / name
        if p.exists():
            return p
    return None


def _call(request: dict) -> dict:
    exe = payoff_binary()
    if exe is None or not exe.exists():
        raise RuntimeError("OCaml payoff binary not built; run product/ocaml/build.sh")
    proc = subprocess.run(
        [str(exe)], input=json.dumps(request), capture_output=True, text=True, timeout=30
    )
    if proc.returncode != 0:
        raise RuntimeError(f"volpayoff failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def replicate(payoff: str) -> Replication:
    out = _call({"cmd": "replicate", "payoff": payoff})
    if not out["ok"]:
        raise PayoffError(out["error"])
    return Replication(
        cash=out["cash"],
        units=out["units"],
        calls=tuple((k, w) for k, w in out["calls"]),
        breakpoints=tuple((x, y) for x, y in out["breakpoints"]),
        tail_slope=out["tail_slope"],
    )


def price_replication(
    rep: Replication, S, T, r, q, call_pricer: Callable[[np.ndarray], np.ndarray]
) -> float:
    price = rep.cash * np.exp(-r * T) + rep.units * S * np.exp(-q * T)
    if rep.calls:
        ks = np.array([k for k, _ in rep.calls])
        ws = np.array([w for _, w in rep.calls])
        price += float(np.dot(ws, np.asarray(call_pricer(ks))))
    return float(price)


def price_payoff_bs(payoff: str, S, T, r, q, sigma) -> float:
    rep = replicate(payoff)
    return price_replication(rep, S, T, r, q, lambda k: bs_price(S, k, T, r, q, sigma, "call"))


def price_payoff_heston(payoff: str, S, T, r, q, params: HestonParams) -> float:
    rep = replicate(payoff)
    return price_replication(rep, S, T, r, q, lambda k: heston_price(S, k, T, r, q, params, "call"))


def arb_check_ocaml(expiries: list[dict], tol: float = 1e-8) -> list[dict]:
    """Static-arbitrage check in OCaml. Each expiry: {t, df, fwd, strikes, calls}."""
    payload = [
        {k: (list(map(float, v)) if k in ("strikes", "calls") else float(v)) for k, v in e.items()}
        for e in expiries
    ]
    out = _call({"cmd": "arb_check", "tol": tol, "expiries": payload})
    if not out["ok"]:
        raise ValueError(out["error"])
    return out["violations"]
