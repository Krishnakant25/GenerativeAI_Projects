"""Calibrate Heston through the surrogate: lookup warm start + batched Levenberg-Marquardt.

1. Warm start. The ensemble's predictions for a fixed sample of prior draws are computed
   once and cached on the ensemble. A target surface is compared with all of them in one
   vectorised step, and the closest few become starting points.
2. Levenberg-Marquardt from those starts, run as one batch. Each iteration evaluates
   every start plus its 10 central-difference neighbours in ONE batched forward pass
   (profiled: 4 ms on CPU, against 25 ms for an exact forward-mode autodiff Jacobian, which
   launches many small kernels). The classical calibrator instead re-prices every quote
   with a Fourier integral for every finite-difference step.

Parameters live in an unconstrained space mapped into the prior box by a sigmoid, so the
search never leaves the region the network was trained on. The Feller cap is not enforced
inside the optimiser; `in_range` on the result says whether the answer is inside the
training distribution, so a caller knows when to fall back to the classical calibrator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from volplatform.surrogate.model import Ensemble
from volplatform.surrogate.space import FEATURE_HI, FEATURE_LO, in_range, sample_params

LOOKUP_SIZE = 20_000
FD_STEP = 1e-3  # in the unconstrained space; float32 rounding ~1e-5 relative


@dataclass(frozen=True)
class SurrogateFit:
    params: np.ndarray  # (5,) v0, kappa, theta, xi, rho
    iv_rmse_surrogate: float  # fit error measured through the surrogate (vol, not vol pts)
    seconds: float
    in_range: bool
    uncertainty: float  # mean ensemble std at the fitted point (vol)
    iterations: int


def _box_to_params(u: torch.Tensor) -> torch.Tensor:
    lo = torch.as_tensor(FEATURE_LO, dtype=u.dtype, device=u.device)
    hi = torch.as_tensor(FEATURE_HI, dtype=u.dtype, device=u.device)
    f = lo + (hi - lo) * torch.sigmoid(u)
    return torch.stack([f[..., 0] ** 2, f[..., 1], f[..., 2] ** 2, f[..., 3], f[..., 4]], dim=-1)


def _params_to_box(p: np.ndarray) -> np.ndarray:
    f = np.stack([np.sqrt(p[:, 0]), p[:, 1], np.sqrt(p[:, 2]), p[:, 3], p[:, 4]], axis=1)
    x = np.clip((f - FEATURE_LO) / (FEATURE_HI - FEATURE_LO), 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def _lookup(ens: Ensemble) -> tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(ens, "_lookup_cache", None)
    if cache is None:
        params = sample_params(LOOKUP_SIZE, np.random.default_rng(424242))
        with torch.no_grad():
            pt = torch.as_tensor(params, dtype=torch.float32, device=ens.y_mean.device)
            ivs = torch.cat([ens(pt[i : i + 10_000]) for i in range(0, len(pt), 10_000)])
        cache = (pt, ivs)
        ens._lookup_cache = cache
    return cache


def calibrate_surrogate(
    target_iv: np.ndarray, ens: Ensemble, n_starts: int = 4, max_iter: int = 30,
    tol: float = 1e-10,
) -> SurrogateFit:  # fmt: skip
    """Fit the five Heston parameters to an (88,) IV grid (NaN = no quote)."""
    t0 = time.perf_counter()
    dev = ens.y_mean.device
    for p in ens.parameters():
        p.requires_grad_(False)
    y = torch.as_tensor(np.asarray(target_iv, float), dtype=torch.float32, device=dev)
    mask = torch.isfinite(y)
    if int(mask.sum()) < 6:
        raise ValueError("need at least 6 finite target vols")
    y = y[mask]

    # 1. warm start from the cached lookup
    lp, liv = _lookup(ens)
    d = ((liv[:, mask] - y) ** 2).mean(1)
    starts = lp[torch.topk(d, n_starts, largest=False).indices].cpu().numpy().astype(float)
    u = torch.as_tensor(_params_to_box(starts), dtype=torch.float32, device=dev)

    # 2. batched Levenberg-Marquardt, Jacobian by central differences in one forward pass
    eye = torch.eye(5, device=dev)
    offsets = torch.cat([torch.zeros(1, 5, device=dev), FD_STEP * eye, -FD_STEP * eye])  # (11, 5)

    def resid_and_jac(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pts = (u[:, None, :] + offsets[None]).reshape(-1, 5)  # (B * 11, 5)
        with torch.no_grad():
            out = ens(_box_to_params(pts))[:, mask].reshape(len(u), 11, -1) - y
        J = (out[:, 1:6] - out[:, 6:11]).transpose(1, 2) / (2 * FD_STEP)  # (B, m, 5)
        return out[:, 0], J

    lam = torch.full((n_starts,), 1e-2, device=dev)
    r, J = resid_and_jac(u)
    cost = (r**2).sum(1)
    iters = 0
    for iters in range(1, max_iter + 1):  # noqa: B007 (reported after the loop)
        JtJ = J.transpose(1, 2) @ J
        g = (J.transpose(1, 2) @ r[..., None])[..., 0]
        damp = torch.diagonal(JtJ, dim1=1, dim2=2)[..., None] * eye + 1e-9 * eye
        step = torch.linalg.solve(JtJ + lam[:, None, None] * damp, -g)
        # One forward pass gives the candidate's residual AND its Jacobian.
        r_new, J_new = resid_and_jac(u + step)
        cost_new = (r_new**2).sum(1)
        better = cost_new < cost
        improvement = torch.where(better, cost - cost_new, torch.zeros_like(cost))
        u = torch.where(better[:, None], u + step, u)
        r = torch.where(better[:, None], r_new, r)
        J = torch.where(better[:, None, None], J_new, J)
        cost = torch.where(better, cost_new, cost)
        lam = torch.where(better, lam * 0.3, lam * 10).clamp(1e-8, 1e8)
        if float(improvement.max()) < tol * len(y):
            break
    best = int(torch.argmin(cost))
    with torch.no_grad():
        params = _box_to_params(u[best : best + 1])
        spread = ens.forward_all(params).std(0)[0][mask].mean().item()
    p = params[0].cpu().numpy().astype(float)
    return SurrogateFit(
        params=p,
        iv_rmse_surrogate=float(torch.sqrt(cost[best] / len(y))),
        seconds=time.perf_counter() - t0,
        in_range=bool(in_range(p[None])[0]),
        uncertainty=spread,
        iterations=iters,
    )
