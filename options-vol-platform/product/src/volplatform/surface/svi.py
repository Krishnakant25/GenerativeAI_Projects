"""SVI and SSVI implied-volatility surfaces, quote cleaning, and arbitrage diagnostics.

Notation: k = ln(K / F) log-moneyness, w(k) = sigma_impl(k)^2 * T total implied variance.

Raw SVI (Gatheral 2004), one expiry:
    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sig^2))
    a level, b wing slope, rho tilt, m shift, sig ATM smoothness.
Valid when b >= 0, |rho| < 1, sig > 0, a + b sig sqrt(1 - rho^2) >= 0 (w >= 0), and Lee's
moment bound b (1 + |rho|) <= 2 (wings no steeper than 2).

Butterfly (density) arbitrage in one slice is absent iff Durrleman's g(k) >= 0 for all k:
    g = (1 - k w' / (2 w))^2 - (w'^2 / 4)(1 / w + 1 / 4) + w'' / 2
Calendar arbitrage is absent iff w(k, T) is non-decreasing in T for every k.

SSVI (Gatheral & Jacquier 2014), the whole surface with three numbers plus ATM variances:
    w(k, theta_t) = theta_t / 2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
    phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))       (power law)
It is free of calendar arbitrage when theta_t increases in T (gamma in [0, 1]) and free of
butterfly arbitrage when eta (1 + |rho|) <= 2 with gamma in (0, 1/2]. Fitting inside those
bounds gives an arbitrage-free surface by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# ---------- raw SVI ----------


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sig: float

    def w(self, k):
        k = np.asarray(k, float)
        d = k - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.sig**2))

    def w1(self, k):
        d = np.asarray(k, float) - self.m
        return self.b * (self.rho + d / np.sqrt(d * d + self.sig**2))

    def w2(self, k):
        d = np.asarray(k, float) - self.m
        return self.b * self.sig**2 / (d * d + self.sig**2) ** 1.5

    def min_w(self) -> float:
        return self.a + self.b * self.sig * np.sqrt(1 - self.rho**2)


def durrleman_g(p: SVIParams, k) -> np.ndarray:
    """Durrleman's condition; negative values mark butterfly arbitrage."""
    k = np.asarray(k, float)
    w, w1, w2 = p.w(k), p.w1(k), p.w2(k)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, weights=None, x0: SVIParams | None = None) -> SVIParams:
    """Least-squares raw-SVI fit of total variance w at log-moneyness k."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, float)
    wmax = float(w.max())

    def resid(x):
        p = SVIParams(*x)
        r = (p.w(k) - w) * wt
        # Penalties (not hard constraints) keep the optimiser smooth near the boundary.
        pen = [1e3 * max(0.0, -p.min_w()), 1e3 * max(0.0, p.b * (1 + abs(p.rho)) - 2.0)]
        return np.concatenate([r, pen])

    i = int(np.argmin(w))
    start = x0 or SVIParams(a=0.5 * w[i], b=0.1, rho=-0.3, m=float(k[i]), sig=0.1)
    lo = [-wmax, 1e-6, -0.999, -1.5, 1e-4]
    hi = [wmax, 2.0, 0.999, 1.5, 2.0]
    x = np.clip([start.a, start.b, start.rho, start.m, start.sig], lo, hi)
    sol = least_squares(resid, x, bounds=(lo, hi), method="trf")
    return SVIParams(*map(float, sol.x))


# ---------- SSVI ----------


@dataclass(frozen=True)
class SSVIParams:
    rho: float
    eta: float
    gamma: float

    def phi(self, theta):
        theta = np.asarray(theta, float)
        return self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))

    def w(self, k, theta):
        k, theta = np.asarray(k, float), np.asarray(theta, float)
        pk = self.phi(theta) * k
        return theta / 2 * (1 + self.rho * pk + np.sqrt((pk + self.rho) ** 2 + 1 - self.rho**2))

    def no_butterfly_condition(self) -> bool:
        return self.eta * (1 + abs(self.rho)) <= 2 + 1e-12 and 0 < self.gamma <= 0.5


def fit_ssvi(k, T, w, theta_of_T: dict[float, float], weights=None) -> SSVIParams:
    """Fit (rho, eta, gamma) with theta_t fixed to the per-expiry ATM total variances."""
    k, T, w = (np.asarray(x, float) for x in (k, T, w))
    th = np.array([theta_of_T[t] for t in T])
    wt = np.ones_like(w) if weights is None else np.asarray(weights, float)

    def resid(x):
        p = SSVIParams(*x)
        pen = 1e3 * max(0.0, p.eta * (1 + abs(p.rho)) - 2.0)  # stay arbitrage-free
        return np.append((p.w(k, th) - w) * wt, pen)

    sol = least_squares(resid, [-0.5, 1.0, 0.3], bounds=([-0.999, 1e-3, 0.01], [0.999, 4.0, 0.5]))
    return SSVIParams(*map(float, sol.x))


def atm_total_variance(slices: dict[float, SVIParams]) -> dict[float, float]:
    """theta_t = w(0, t), made non-decreasing in T (cumulative max): SSVI stays calendar-free."""
    out, running = {}, 0.0
    for T in sorted(slices):
        running = max(running, float(slices[T].w(0.0)))
        out[T] = running
    return out


# ---------- cleaning and the full surface ----------


@dataclass
class CleaningReport:
    n_in: int
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def n_out(self) -> int:
        return self.n_in - sum(self.dropped.values())


def clean_quotes(
    chain: pd.DataFrame,
    max_rel_spread: float = 0.5,
    min_mid: float = 0.05,
    mad_cut: float = 4.0,
    floor_vol: float = 0.005,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Drop quotes a surface should not be fitted to, recording why.

    1. no implied vol (outside no-arbitrage bounds)    2. bid/ask wider than 50% of mid
    3. mid below 5 cents (tick-dominated)                4. residual outliers: per expiry, fit SVI,
       drop points whose vol error exceeds max(4 MAD, 0.5 vol pt), and refit
    """
    rep = CleaningReport(n_in=len(chain))
    c = chain.copy()

    def drop(mask, reason):
        nonlocal c
        rep.dropped[reason] = rep.dropped.get(reason, 0) + int(mask.sum())
        c = c[~mask]

    drop(c["iv"].isna().to_numpy(), "no_iv")
    drop((c["spread"] / c["mid"] > max_rel_spread).to_numpy(), "wide_spread")
    drop((c["mid"] < min_mid).to_numpy(), "tiny_price")
    keep = []
    for _, g in c.groupby("T"):
        if len(g) < 6:
            keep.append(g)
            continue
        p = fit_svi(g["k"], g["iv"] ** 2 * g["T"])
        fit_vol = np.sqrt(np.maximum(p.w(g["k"]), 1e-12) / g["T"])
        err = (g["iv"] - fit_vol).to_numpy()
        mad = np.median(np.abs(err - np.median(err))) * 1.4826
        bad = np.abs(err) > max(mad_cut * mad, floor_vol)
        rep.dropped["outlier"] = rep.dropped.get("outlier", 0) + int(bad.sum())
        keep.append(g[~bad])
    c = pd.concat(keep) if keep else c.iloc[0:0]
    return c.reset_index(drop=True), rep


@dataclass
class SurfaceFit:
    slices: dict[float, SVIParams]
    ssvi: SSVIParams
    theta: dict[float, float]
    slice_rmse: dict[float, float]  # vol points
    ssvi_rmse: float  # vol points
    butterfly_min_g: dict[float, float]  # per-slice min Durrleman g (negative = arbitrage)
    calendar_violations: int  # grid points where SVI slices cross in total variance
    cleaning: CleaningReport

    def iv(self, k, T) -> np.ndarray:
        """SSVI implied vol at (k, T); see `ssvi_iv`."""
        return ssvi_iv(self.ssvi, self.theta, k, T)


def ssvi_iv(ssvi: SSVIParams, theta_of_T: dict[float, float], k, T) -> np.ndarray:
    """SSVI implied vol at (k, T), theta interpolated between the fitted maturities.

    Outside the fitted range the vol is held flat in T (the value at the nearest fitted
    maturity). Extrapolating total variance instead blows ATM vol up as T -> 0.
    """
    Ts = np.array(sorted(theta_of_T))
    Tc = np.clip(T, Ts[0], Ts[-1])
    th = np.interp(Tc, Ts, [theta_of_T[t] for t in Ts])
    return np.sqrt(ssvi.w(k, th) / Tc)


def fit_surface(chain: pd.DataFrame, clean: bool = True) -> SurfaceFit:
    c, rep = (
        clean_quotes(chain) if clean else (chain.dropna(subset=["iv"]), CleaningReport(len(chain)))
    )
    slices, rmse, ming = {}, {}, {}
    grid = np.linspace(-1.0, 1.0, 401)
    for T, g in c.groupby("T"):
        if len(g) < 5:
            continue
        p = fit_svi(g["k"], g["iv"] ** 2 * T)
        slices[float(T)] = p
        rmse[float(T)] = float(np.sqrt(np.mean((np.sqrt(p.w(g["k"]) / T) - g["iv"]) ** 2)) * 100)
        ming[float(T)] = float(durrleman_g(p, grid).min())
    if not slices:
        raise ValueError("no expiry has enough clean quotes to fit")
    Ts = sorted(slices)
    pairs = zip(Ts, Ts[1:], strict=False)
    cal = sum(int((slices[b].w(grid) < slices[a].w(grid) - 1e-10).sum()) for a, b in pairs)
    theta = atm_total_variance(slices)
    cc = c[c["T"].isin(slices)]
    ssvi = fit_ssvi(cc["k"], cc["T"], cc["iv"] ** 2 * cc["T"], theta)
    model = np.sqrt(ssvi.w(cc["k"], np.array([theta[t] for t in cc["T"]])) / cc["T"])
    ssvi_rmse = float(np.sqrt(np.mean((model - cc["iv"]) ** 2)) * 100)
    return SurfaceFit(slices, ssvi, theta, rmse, ssvi_rmse, ming, cal, rep)
