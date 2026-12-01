"""The surrogate's input space (Heston parameters) and output space (an implied-vol grid).

Output grid: 8 maturities x 11 strikes. Strikes are placed in standard-deviation units,
    k_ij = z_j * 0.2 * sqrt(T_i),   z in [-2.5, 1.5]
so each maturity covers a comparable slice of the distribution (a fixed k grid would be
absurdly wide at 2 weeks and too narrow at 2 years). k = ln(K / F).

Input prior: uniform over a box, with vols sampled uniformly (sqrt(v0), sqrt(theta)) and the
Feller ratio xi^2 / (2 kappa theta) capped at 10, the range where the COS pricer that
generates training data is accurate to < 1e-7 (see heston_cos). Anything outside the box is
out of distribution: the surrogate flags it rather than extrapolating silently.
"""

from __future__ import annotations

import numpy as np

T_GRID = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
Z_GRID = np.linspace(-2.5, 1.5, 11)
K_GRID = Z_GRID[None, :] * 0.2 * np.sqrt(T_GRID)[:, None]  # (8, 11)
N_OUT = K_GRID.size

NAMES = ("v0", "kappa", "theta", "xi", "rho")
# Box on the features the network sees: (vol0, kappa, vol_bar, xi, rho)
FEATURE_LO = np.array([0.07, 0.5, 0.07, 0.1, -0.95])
FEATURE_HI = np.array([0.50, 8.0, 0.50, 1.5, 0.3])
MAX_FELLER_RATIO = 10.0


def to_features(params: np.ndarray) -> np.ndarray:
    """(n, 5) Heston params -> (n, 5) features (sqrt of the two variances)."""
    p = np.atleast_2d(np.asarray(params, float))
    f = p.copy()
    f[:, 0], f[:, 2] = np.sqrt(np.maximum(p[:, 0], 0)), np.sqrt(np.maximum(p[:, 2], 0))
    return f


def from_features(f: np.ndarray) -> np.ndarray:
    f = np.atleast_2d(np.asarray(f, float))
    p = f.copy()
    p[:, 0], p[:, 2] = f[:, 0] ** 2, f[:, 2] ** 2
    return p


def feller_ratio(params: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(params)
    return p[:, 3] ** 2 / (2 * p[:, 1] * p[:, 2])


def in_range(params: np.ndarray) -> np.ndarray:
    """True where the parameters lie inside the training distribution."""
    f = to_features(params)
    box = np.all((f >= FEATURE_LO - 1e-12) & (f <= FEATURE_HI + 1e-12), axis=1)
    return box & (feller_ratio(params) <= MAX_FELLER_RATIO + 1e-9)


def sample_params(n: int, rng: np.random.Generator) -> np.ndarray:
    """n parameter sets drawn uniformly from the prior (rejection on the Feller cap)."""
    out = []
    while sum(len(o) for o in out) < n:
        f = rng.uniform(FEATURE_LO, FEATURE_HI, size=(2 * n, 5))
        p = from_features(f)
        out.append(p[feller_ratio(p) <= MAX_FELLER_RATIO])
    return np.concatenate(out)[:n]
