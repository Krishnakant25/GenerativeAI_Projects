"""Heston Monte Carlo with Andersen's Quadratic-Exponential (QE) scheme.

Why not Euler: v_{t+dt} = v + kappa(theta - v)dt + xi sqrt(v dt) Z goes negative whenever
Z is very negative, and sqrt(negative) breaks the next step. QE instead draws v_{t+dt} from
a distribution that matches its exact conditional mean m and variance s^2:

- psi = s^2/m^2 <= 1.5: v' = a (b + Z)^2, a squared Gaussian (always >= 0)
- psi  > 1.5:          v' = 0 with probability p, else an exponential tail (always >= 0)

The log-spot step integrates v with weights gamma1 = gamma2 = 1/2 and uses Andersen's
martingale-corrected drift K0*, so the discretised forward is exact.

This NumPy version is the reference; `backend="auto"` uses the parallel Rust core.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from volplatform._accel import HAVE_RUST, rust
from volplatform.models.heston import HestonParams
from volplatform.montecarlo.gbm import MCResult

PSI_C = 1.5


def _qe_paths(S, T, r, q, p: HestonParams, n_steps, n_paths, rng, record: bool = False):
    dt = T / n_steps
    k, th, xi, rho = p.kappa, p.theta, p.xi, p.rho
    e = np.exp(-k * dt)
    c1 = xi * xi * e * (1 - e) / k
    c2 = th * xi * xi * (1 - e) ** 2 / (2 * k)
    k1 = 0.5 * dt * (k * rho / xi - 0.5) - rho / xi
    k2 = 0.5 * dt * (k * rho / xi - 0.5) + rho / xi
    k3 = 0.5 * dt * (1 - rho * rho)
    k4 = k3
    A = k2 + 0.5 * k4

    x = np.full(n_paths, np.log(S))
    v = np.full(n_paths, p.v0)
    vmin = np.inf
    if record:
        xs, vs = [x.copy()], [v.copy()]
    for _ in range(n_steps):
        m = th + (v - th) * e
        psi = (v * c1 + c2) / (m * m)
        quad_ = psi <= PSI_C
        v_next = np.empty(n_paths)
        k0 = np.empty(n_paths)

        inv = 2.0 / psi[quad_]
        b2 = inv - 1 + np.sqrt(inv * (inv - 1))
        a = m[quad_] / (1 + b2)
        zv = rng.standard_normal(quad_.sum())
        v_next[quad_] = a * (np.sqrt(b2) + zv) ** 2
        k0[quad_] = -A * b2 * a / (1 - 2 * A * a) + 0.5 * np.log(1 - 2 * A * a)

        ex = ~quad_
        pp = (psi[ex] - 1) / (psi[ex] + 1)
        beta = (1 - pp) / m[ex]
        u = rng.random(ex.sum())
        with np.errstate(divide="ignore"):
            tail = np.log((1 - pp) / (1 - u)) / beta
        v_next[ex] = np.where(u <= pp, 0.0, tail)
        k0[ex] = -np.log(pp + beta * (1 - pp) / (beta - A))

        k0 -= (k1 + 0.5 * k3) * v
        z = rng.standard_normal(n_paths)
        x += (
            (r - q) * dt
            + k0
            + k1 * v
            + k2 * v_next
            + np.sqrt(np.maximum(k3 * v + k4 * v_next, 0)) * z
        )
        v = v_next
        vmin = min(vmin, float(v.min()))
        if record:
            xs.append(x.copy())
            vs.append(v.copy())
    if record:
        return np.exp(np.stack(xs, axis=1)), np.stack(vs, axis=1)
    return np.exp(x), vmin


def simulate_heston_paths(
    S, T, r, q, params: HestonParams, n_steps: int, n_paths: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Full QE paths: (spot, variance), each of shape (n_paths, n_steps + 1). NumPy only."""
    return _qe_paths(S, T, r, q, params, n_steps, n_paths, rng, record=True)


def simulate_heston_qe(
    S, T, r, q, params: HestonParams, n_steps: int, n_paths: int, rng: np.random.Generator,
    backend: Literal["auto", "python", "rust"] = "auto",
) -> np.ndarray:  # fmt: skip
    """Terminal prices S_T under Heston."""
    return _simulate(S, T, r, q, params, n_steps, n_paths, rng, backend)[0]


def _simulate(S, T, r, q, params, n_steps, n_paths, rng, backend):
    use_rust = backend == "rust" or (backend == "auto" and HAVE_RUST)
    if use_rust:
        if not HAVE_RUST:
            raise RuntimeError("Rust backend requested but volcore is not installed")
        seed = int(rng.integers(0, 2**63 - 1))
        st, vmin = rust.heston_qe_terminal(
            float(S), float(T), float(r), float(q),
            params.v0, params.kappa, params.theta, params.xi, params.rho,
            int(n_steps), int(n_paths), seed,
        )  # fmt: skip
        return np.asarray(st), vmin
    return _qe_paths(S, T, r, q, params, n_steps, n_paths, rng)


def mc_heston_price(
    S, K, T, r, q, params: HestonParams, option_type: str, n_steps: int, n_paths: int,
    rng: np.random.Generator, backend: Literal["auto", "python", "rust"] = "auto",
) -> MCResult:  # fmt: skip
    st, _ = _simulate(S, T, r, q, params, n_steps, n_paths, rng, backend)
    w = 1.0 if option_type == "call" else -1.0
    y = np.exp(-r * T) * np.maximum(w * (st - K), 0.0)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n_paths)), n_paths)
