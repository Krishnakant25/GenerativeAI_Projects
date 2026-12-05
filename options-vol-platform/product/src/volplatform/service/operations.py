"""Every platform capability as a named operation with a validated input contract.

One table (`OPERATIONS`) drives everything: the HTTP API exposes it, the UI calls it, the
scheduler runs it, the audit log records it, and the P12 copilot will see it as its tool
list. `Platform.execute` is the single entry point, so no path skips validation or audit.

Slow operations (fitting, calibration, collection) run as background jobs; the rest answer
inline.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from volplatform import __version__
from volplatform.service import schemas as S
from volplatform.service.settings import Settings
from volplatform.service.state import AuditLog, Database, Registry, canonical, now_iso, sha256


class OperationError(Exception):
    """A request the platform understood but cannot serve (missing data, bad payoff...)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Operation:
    name: str
    schema: type[BaseModel]
    handler: Callable[[Platform, BaseModel], dict]
    summary: str
    job: bool = False  # run in the background, return a job id
    writes: bool = False  # changes stored state


OPERATIONS: dict[str, Operation] = {}


def operation(name: str, schema, summary: str, job: bool = False, writes: bool = False):
    def register(fn):
        OPERATIONS[name] = Operation(name, schema, fn, summary, job, writes)
        return fn

    return register


def jsonable(obj):
    """Recursively turn NumPy/pandas values into JSON-safe Python (NaN and inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        x = float(obj)
        return x if np.isfinite(x) else None
    if isinstance(obj, pd.Timestamp | datetime):
        return obj.isoformat()
    return obj


class Platform:
    def __init__(self, settings: Settings, max_workers: int = 2):
        self.settings = settings
        self.db = Database(settings.state_dir / "platform.sqlite3")
        self.audit = AuditLog(self.db)
        self.registry = Registry(self.db)
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="job")
        self._vol_cache: dict = {}
        with self.db.connect() as con:  # jobs left running by a crash are not running
            con.execute(
                "UPDATE jobs SET status = 'failed', error = 'interrupted by restart', "
                "finished = ? WHERE status IN ('queued', 'running')",
                (now_iso(),),
            )

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    # ---------- the single entry point ----------

    def execute(self, name: str, payload: dict, actor: str) -> dict:
        op = OPERATIONS.get(name)
        if op is None:
            raise OperationError(f"unknown operation {name!r}", 404)
        t0 = time.perf_counter()
        try:
            args = op.schema.model_validate(payload or {})
            result = jsonable(op.handler(self, args))
        except ValidationError as e:
            self._audit(actor, name, payload, "rejected", _brief(e), None, t0)
            raise
        except OperationError as e:
            self._audit(actor, name, payload, "error", str(e), None, t0)
            raise
        except Exception as e:
            self._audit(actor, name, payload, "error", f"{type(e).__name__}: {e}", None, t0)
            raise
        self._audit(actor, name, payload, "ok", None, sha256(canonical(result)), t0)
        return result

    def _audit(self, actor, name, payload, status, error, digest, t0):
        self.audit.append(actor, name, payload, status, error, digest,
                          (time.perf_counter() - t0) * 1000)  # fmt: skip

    # ---------- background jobs ----------

    def submit(self, name: str, payload: dict, actor: str) -> dict:
        op = OPERATIONS.get(name)
        if op is None:
            raise OperationError(f"unknown operation {name!r}", 404)
        op.schema.model_validate(payload or {})  # reject bad input now, not in the job
        job_id = uuid.uuid4().hex
        with self.db.connect() as con:
            con.execute(
                "INSERT INTO jobs (id, operation, payload, actor, status, created) "
                "VALUES (?, ?, ?, ?, 'queued', ?)",
                (job_id, name, canonical(payload), actor, now_iso()),
            )
        self.pool.submit(self._run_job, job_id, name, payload, actor)
        return self.job(job_id)

    def _run_job(self, job_id: str, name: str, payload: dict, actor: str) -> None:
        with self.db.connect() as con:
            con.execute("UPDATE jobs SET status = 'running', started = ? WHERE id = ?",
                        (now_iso(), job_id))  # fmt: skip
        try:
            result, status, error = self.execute(name, payload, actor), "succeeded", None
        except Exception as e:  # recorded in the job and the audit log
            result, status, error = None, "failed", str(e) or type(e).__name__
        with self.db.connect() as con:
            con.execute(
                "UPDATE jobs SET status = ?, result = ?, error = ?, finished = ? WHERE id = ?",
                (status, canonical(result) if result is not None else None, error,
                 now_iso(), job_id),
            )  # fmt: skip

    def job(self, job_id: str) -> dict | None:
        with self.db.connect() as con:
            row = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    # ---------- market state shared by the risk operations ----------

    def market(self, m: S.MarketIn):
        from volplatform.risk import Market, flat_vol
        from volplatform.surface import SSVIParams, ssvi_iv

        if m.vol is not None:
            return Market(m.spot, m.r or 0.0, m.q or 0.0, flat_vol(m.vol)), None
        model = self.registry.get("surface", m.underlying, m.surface_version)
        if model is None:
            raise OperationError(
                f"no fitted surface for {m.underlying}; run surface.fit first", 404
            )
        key = (model["name"], model["version"])
        if key not in self._vol_cache:
            p = model["payload"]
            ssvi = SSVIParams(**p["ssvi"])
            theta = {float(t): float(v) for t, v in p["theta"]}
            self._vol_cache[key] = lambda k, T, s=ssvi, th=theta: ssvi_iv(s, th, k, T)
        p = model["payload"]
        mk = Market(
            m.spot or p["spot"],
            p["r"] if m.r is None else m.r,
            p["q"] if m.q is None else m.q,
            self._vol_cache[key],
            ref_spot=p["spot"],
        )
        return mk, {"surface": model["name"], "version": model["version"]}


def _brief(e: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}" for x in e.errors()[:5]
    )


def _book(positions):
    from volplatform.risk import Book, Position

    return Book([Position(**p.model_dump()) for p in positions])


def _fingerprint(*parts) -> str:
    return sha256(canonical([__version__, *parts]))


def _chain(platform: Platform, underlying: str, max_T: float, max_abs_k: float):
    from volplatform.data.chain import build_chain
    from volplatform.data.store import load_snapshot

    try:
        snap = load_snapshot(underlying, root=platform.settings.data_dir)
    except FileNotFoundError as e:
        raise OperationError(str(e), 404) from e
    chain, infos = build_chain(snap)
    if chain.empty:
        raise OperationError(f"no usable quotes in the latest {underlying} snapshot")
    chain = chain[(chain["T"] <= max_T) & (chain["k"].abs() <= max_abs_k) & chain["iv"].notna()]
    if len(chain) < 10:
        raise OperationError(
            f"only {len(chain)} usable quotes for {underlying} within T <= {max_T}, "
            f"|k| <= {max_abs_k}; the snapshot may be from a closed market"
        )
    return snap, chain, infos


# =====================================================================================
# Pricing
# =====================================================================================


@operation("price.bs", S.PriceIn, "Black-Scholes price and Greeks of a European option.")
def _price_bs(p: Platform, a: S.PriceIn) -> dict:
    from volplatform.pricing import bs_greeks, bs_price

    args = (a.spot, a.strike, a.T, a.r, a.q, a.sigma, a.option_type)
    g = bs_greeks(*args)
    return {"price": bs_price(*args), **{k: getattr(g, k) for k in
            ("delta", "gamma", "vega", "theta", "rho")},
            "units": "vega and rho per 1.00 change, theta per year"}  # fmt: skip


@operation("vol.implied", S.ImpliedVolIn, "Implied volatility of an option price (null if none).")
def _implied(p: Platform, a: S.ImpliedVolIn) -> dict:
    from volplatform.vol import implied_vol, price_bounds

    iv = implied_vol(a.price, a.spot, a.strike, a.T, a.r, a.q, a.option_type)
    out = {"implied_vol": iv}
    if not np.isfinite(iv):
        lo, hi = (price_bounds(a.spot, a.strike, a.T, a.r, a.q, a.option_type) if a.T > 0
                  else (None, None))  # fmt: skip
        out["reason"] = "price outside no-arbitrage bounds or carries no volatility information"
        out["bounds"] = [lo, hi]
    return out


@operation("price.heston", S.HestonPriceIn, "Heston price of a European option (Fourier).")
def _price_heston(p: Platform, a: S.HestonPriceIn) -> dict:
    from volplatform.models import HestonParams, heston_price
    from volplatform.vol import implied_vol

    hp = HestonParams(**a.params.model_dump())
    price = heston_price(a.spot, a.strike, a.T, a.r, a.q, hp, a.option_type)
    iv = implied_vol(price, a.spot, a.strike, a.T, a.r, a.q, a.option_type)
    return {"price": price, "implied_vol": iv, "feller_ok": hp.feller_ok()}


@operation("price.payoff", S.PayoffIn,
           "Price a piecewise-linear payoff by exact static replication (OCaml DSL).")  # fmt: skip
def _price_payoff(p: Platform, a: S.PayoffIn) -> dict:
    from volplatform.contracts import PayoffError, price_replication, replicate
    from volplatform.models import HestonParams, heston_price
    from volplatform.pricing import bs_price

    try:
        rep = replicate(a.payoff)
    except PayoffError as e:
        raise OperationError(f"payoff rejected: {e}") from e
    except RuntimeError as e:
        raise OperationError(str(e), 503) from e
    if a.sigma is not None:
        model = f"black-scholes sigma={a.sigma}"

        def calls(k):
            return bs_price(a.spot, k, a.T, a.r, a.q, a.sigma, "call")

    else:
        hp = HestonParams(**a.heston.model_dump())
        model = f"heston {hp}"

        def calls(k):
            return heston_price(a.spot, k, a.T, a.r, a.q, hp, "call")

    return {
        "price": price_replication(rep, a.spot, a.T, a.r, a.q, calls),
        "model": model,
        "replication": {"cash": rep.cash, "units_of_stock": rep.units,
                        "calls": [{"strike": k, "weight": w} for k, w in rep.calls]},
    }  # fmt: skip


# =====================================================================================
# Market data and surfaces
# =====================================================================================


@operation("data.snapshots", S.Empty, "List stored option-chain snapshots.")
def _snapshots(p: Platform, a: S.Empty) -> dict:
    from volplatform.data.store import list_snapshots

    df = list_snapshots(p.settings.data_dir)
    return {"snapshots": df.to_dict("records")}


@operation("data.collect", S.CollectIn, "Fetch and store live option chains.", job=True,
           writes=True)  # fmt: skip
def _collect(p: Platform, a: S.CollectIn) -> dict:
    from volplatform.data.collector import collect, save_snapshot, yfinance_fetch

    if not p.settings.allow_network:
        raise OperationError("network access is disabled on this deployment", 403)
    fetch = p.settings.fetch or yfinance_fetch
    now = datetime.now(UTC)
    saved, failed = [], {}
    for u in a.underlyings:
        try:
            df = collect(u, fetch, now)
            saved.append({"underlying": u, "rows": len(df),
                          "path": str(save_snapshot(df, p.settings.data_dir))})  # fmt: skip
        except Exception as e:
            failed[u] = f"{type(e).__name__}: {e}"
    if not saved:
        raise OperationError(f"every fetch failed: {failed}", 502)
    return {"saved": saved, "failed": failed}


@operation("data.demo", S.DemoIn,
           "Store a synthetic snapshot with a known answer (works air-gapped).",
           writes=True)  # fmt: skip
def _demo(p: Platform, a: S.DemoIn) -> dict:
    from volplatform.data.collector import collect, save_snapshot
    from volplatform.data.synthetic import synthetic_snapshot
    from volplatform.models import HestonParams

    truth = HestonParams(v0=0.03, kappa=2.5, theta=0.045, xi=0.6, rho=-0.7)
    now = datetime.now(UTC).replace(microsecond=0, tzinfo=None)
    snap = synthetic_snapshot(truth, spot=a.spot, noise=a.noise, seed=a.seed,
                              underlying=a.underlying, now=now)  # fmt: skip
    raw = snap.rename(columns={"last": "lastPrice", "open_interest": "openInterest",
                               "yf_implied_vol": "impliedVolatility",
                               "last_trade_ts": "lastTradeDate"})  # fmt: skip
    df = collect(a.underlying, lambda u: (a.spot, raw), now.replace(tzinfo=UTC))
    path = save_snapshot(df, p.settings.data_dir)
    return {"underlying": a.underlying, "rows": len(df), "path": str(path),
            "true_heston": vars(truth)}  # fmt: skip


@operation("surface.fit", S.SurfaceIn,
           "Fit an arbitrage-checked SSVI surface to the latest snapshot.", job=True,
           writes=True)  # fmt: skip
def _surface_fit(p: Platform, a: S.SurfaceIn) -> dict:
    from volplatform.surface import fit_surface

    snap, chain, _ = _chain(p, a.underlying, a.max_T, a.max_abs_k)
    ts = str(pd.Timestamp(snap["snapshot_ts"].iloc[0]))
    fp = _fingerprint("surface", a.underlying, ts, a.model_dump())
    hit = p.registry.find("surface", a.underlying, fp)
    if hit:
        return {"cached": True, **_model_summary(hit)}
    fit = fit_surface(chain)
    Ts = sorted(fit.theta)
    k_grid = np.linspace(-a.max_abs_k, a.max_abs_k, 41)
    used = chain[chain["T"].isin(fit.slices)]
    sample = used.sample(min(len(used), 600), random_state=0) if len(used) > 600 else used
    payload = {
        "underlying": a.underlying,
        "snapshot_ts": ts,
        "spot": float(snap["spot"].iloc[0]),
        "r": float(chain["r"].median()),
        "q": float(chain["q"].median()),
        "ssvi": vars(fit.ssvi),
        "theta": [[t, fit.theta[t]] for t in Ts],
        "quality": {
            "ssvi_rmse_volpts": fit.ssvi_rmse,
            "svi_slice_rmse_volpts": {f"{t:.4f}": v for t, v in fit.slice_rmse.items()},
            "slices_with_butterfly_arbitrage": sum(g < 0 for g in fit.butterfly_min_g.values()),
            "calendar_crossings": fit.calendar_violations,
            "ssvi_arbitrage_free_by_construction": fit.ssvi.no_butterfly_condition(),
            "cleaning": {"in": fit.cleaning.n_in, "dropped": fit.cleaning.dropped},
        },
        "grid": {"k": k_grid, "T": Ts, "iv": [fit.iv(k_grid, t) for t in Ts]},
        "quotes": sample[["T", "k", "iv"]].round(6).to_dict("records"),
    }
    model = p.registry.register("surface", a.underlying, jsonable(payload), fp)
    return {"cached": False, **_model_summary(model)}


def _model_summary(m: dict) -> dict:
    return {"kind": m["kind"], "name": m["name"], "version": m["version"],
            "active": m["active"], "created": m["created"]}  # fmt: skip


@operation("calibrate.heston", S.CalibrateIn,
           "Calibrate Heston to the latest snapshot (classical or neural surrogate).",
           job=True, writes=True)  # fmt: skip
def _calibrate(p: Platform, a: S.CalibrateIn) -> dict:
    snap, chain, _ = _chain(p, a.underlying, a.max_T, a.max_abs_k)
    if len(chain) > a.max_quotes:  # keep the most liquid: tightest relative spread
        chain = chain.assign(rel=chain["spread"] / chain["mid"]).nsmallest(a.max_quotes, "rel")
    ts = str(pd.Timestamp(snap["snapshot_ts"].iloc[0]))
    fp = _fingerprint("heston", a.underlying, ts, a.model_dump())
    hit = p.registry.find("heston", a.underlying, fp)
    if hit:
        return {"cached": True, **_model_summary(hit), **hit["payload"]["fit"]}
    if a.method == "classical":
        from volplatform.calibration import calibrate_heston

        c = calibrate_heston(chain)
        fit = {"method": "classical", "params": vars(c.params), "iv_rmse_volpts": c.iv_rmse * 100,
               "iv_max_abs_volpts": c.iv_max_abs * 100, "seconds": c.seconds,
               "n_quotes": c.n_quotes, "feller_ok": c.feller_ok}  # fmt: skip
    else:
        fit = _calibrate_surrogate(p, chain)
    payload = {"underlying": a.underlying, "snapshot_ts": ts, "fit": fit}
    m = p.registry.register("heston", a.underlying, jsonable(payload), fp)
    return {"cached": False, **_model_summary(m), **jsonable(fit)}


def _calibrate_surrogate(p: Platform, chain: pd.DataFrame) -> dict:
    """Interpolate market vols onto the surrogate's grid, then calibrate through it."""
    try:
        import torch  # noqa: F401

        from volplatform.surrogate.calibrate import calibrate_surrogate
        from volplatform.surrogate.model import Ensemble
        from volplatform.surrogate.space import K_GRID, T_GRID
    except ImportError as e:
        raise OperationError("surrogate method needs the 'ml' extra (PyTorch)", 503) from e
    folder = p.settings.model_dir / "surrogate_v1"
    if not (folder / "meta.json").exists():
        raise OperationError(f"no trained surrogate at {folder}", 503)
    ens = Ensemble.load(folder)
    target = np.full(K_GRID.size, np.nan)
    for i, T in enumerate(T_GRID):
        Tc = chain["T"].unique()
        near = Tc[np.abs(Tc - T) <= 0.15 * T + 2 / 365]
        if len(near) == 0:
            continue
        g = chain[chain["T"] == near[np.argmin(np.abs(near - T))]].sort_values("k")
        inside = (K_GRID[i] >= g["k"].min()) & (K_GRID[i] <= g["k"].max())
        target[i * K_GRID.shape[1] : (i + 1) * K_GRID.shape[1]] = np.where(
            inside, np.interp(K_GRID[i], g["k"], g["iv"]), np.nan
        )
    if np.isfinite(target).sum() < 6:
        raise OperationError("too few quotes land on the surrogate grid (needs 18d-2y)")
    f = calibrate_surrogate(target, ens)
    return {"method": "surrogate", "params": dict(zip(("v0", "kappa", "theta", "xi", "rho"),
                                                      f.params, strict=True)),
            "iv_rmse_volpts": f.iv_rmse_surrogate * 100, "seconds": f.seconds,
            "n_quotes": int(np.isfinite(target).sum()), "in_training_range": f.in_range,
            "ensemble_spread_volpts": f.uncertainty * 100,
            "note": "error measured through the surrogate on grid-interpolated quotes"}  # fmt: skip


# =====================================================================================
# Risk
# =====================================================================================


@operation("risk.greeks", S.BookIn, "Per-leg and total Greeks of a book.")
def _greeks(p: Platform, a: S.BookIn) -> dict:
    from volplatform.risk import greeks_table

    m, src = p.market(a.market)
    book = _book(a.positions)
    t = greeks_table(book, m)
    return {"value": book.value(m), "greeks": t.to_dict("records"), "market": _mk(m, src)}


@operation("risk.scenarios", S.RiskIn, "Full-revaluation P&L over spot x vol shocks.")
def _scenarios(p: Platform, a: S.RiskIn) -> dict:
    from volplatform.risk import scenario_grid

    m, src = p.market(a.market)
    g = scenario_grid(_book(a.positions), m, a.spot_returns, a.vol_shifts, a.days_forward / 365)
    return {"spot_returns": list(g.index), "vol_shifts": list(g.columns),
            "pnl": g.to_numpy(), "market": _mk(m, src)}  # fmt: skip


@operation("risk.var", S.VarIn, "Historical-simulation VaR and expected shortfall, 1 day.")
def _var(p: Platform, a: S.VarIn) -> dict:
    from volplatform.risk import historical_var

    m, src = p.market(a.market)
    if a.returns is not None:
        rets, source = np.asarray(a.returns), f"{len(a.returns)} supplied returns"
    else:
        s = a.simulate
        rets = np.random.default_rng(s.seed).normal(0, s.annual_vol / np.sqrt(252), s.n)
        source = f"{s.n} simulated normal returns, {s.annual_vol:.0%} annual vol, seed {s.seed}"
    r = historical_var(_book(a.positions), m, rets, level=a.level)
    return {"var": r.var, "expected_shortfall": r.es, "level": a.level, "scenarios": source,
            "pnl_quantiles": dict(zip(("p1", "p5", "p50", "p95", "p99"),
                                      np.quantile(r.pnl, [0.01, 0.05, 0.5, 0.95, 0.99]),
                                      strict=True)),
            "market": _mk(m, src)}  # fmt: skip


@operation("risk.attribution", S.AttributionIn, "Explain a market move's P&L by Greek.")
def _attribution(p: Platform, a: S.AttributionIn) -> dict:
    from volplatform.risk import attribute_pnl

    m0, src = p.market(a.market)
    m1 = m0.bumped(a.spot_return, a.vol_shift, a.days / 365)
    return {"attribution": attribute_pnl(_book(a.positions), m0, m1), "market": _mk(m0, src)}


def _mk(m, src) -> dict:
    return {"spot": m.spot, "r": m.r, "q": m.q, "surface": src}


# =====================================================================================
# Models and audit
# =====================================================================================


@operation("models.list", S.Empty, "List fitted models and which version is active.")
def _models(p: Platform, a: S.Empty) -> dict:
    return {"models": p.registry.list()}


@operation("models.get", S.ModelRef, "Fetch one model version (default: the active one).")
def _model_get(p: Platform, a: S.ModelRef) -> dict:
    m = p.registry.get(a.kind, a.name, a.version)
    if m is None:
        raise OperationError(f"no {a.kind} model {a.name!r} version {a.version or 'active'}", 404)
    return m


@operation("models.promote", S.PromoteIn, "Make a stored version active (e.g. roll back).",
           writes=True)  # fmt: skip
def _promote(p: Platform, a: S.PromoteIn) -> dict:
    if not p.registry.promote(a.kind, a.name, a.version):
        raise OperationError(f"no {a.kind} model {a.name!r} version {a.version}", 404)
    return {"active": {"kind": a.kind, "name": a.name, "version": a.version}}


@operation("audit.tail", S.AuditIn, "Most recent audit records, newest first.")
def _audit_tail(p: Platform, a: S.AuditIn) -> dict:
    return {"records": p.audit.tail(a.limit)}


@operation("audit.verify", S.Empty, "Check the audit log's hash chain end to end.")
def _audit_verify(p: Platform, a: S.Empty) -> dict:
    return p.audit.verify()


# =====================================================================================
# Copilot
# =====================================================================================


@operation("copilot.ask", S.AskIn,
           "Ask the risk copilot (local LLM using the read-only tools above).")  # fmt: skip
def _copilot_ask(p: Platform, a: S.AskIn) -> dict:
    try:
        import anyio

        from volplatform.copilot.cli import ask
    except ImportError as e:
        raise OperationError("the copilot needs the 'copilot' extra (mcp, httpx)", 503) from e
    import os

    url = os.environ.get("VOLPLATFORM_OLLAMA_URL", "http://localhost:11434")
    model = os.environ.get("VOLPLATFORM_COPILOT_MODEL", "qwen2.5:7b")
    ans = anyio.run(ask, p, a.question, model, url)
    if ans.error:
        raise OperationError(f"copilot unavailable: {ans.error}", 503)
    return {
        "answer": ans.answer,
        "verified": not ans.guarded and not ans.unsupported_final,
        "retried": ans.retried,
        "guarded": ans.guarded,
        "seconds": ans.seconds,
        "model": model,
        "tool_calls": [{"tool": c.name, "arguments": c.arguments, "error": c.is_error,
                        "result": c.result[:2000]} for c in ans.tool_calls],
    }  # fmt: skip
