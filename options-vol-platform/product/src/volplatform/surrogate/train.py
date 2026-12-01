"""Train the surrogate ensemble. Masked MSE on standardised IVs (NaN targets are skipped)."""

from __future__ import annotations

import time

import numpy as np
import torch

from volplatform.surrogate.model import Ensemble, mlp, normalise_features
from volplatform.surrogate.space import to_features


def _masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((pred - y) ** 2 * mask).sum() / mask.sum().clamp_min(1)


def train_ensemble(
    params: np.ndarray,
    ivs: np.ndarray,
    members: int = 5,
    epochs: int = 40,
    batch: int = 4096,
    lr: float = 2e-3,
    width: int = 512,
    depth: int = 4,
    val_frac: float = 0.02,
    device: str | None = None,
    seed: int = 0,
    log=print,
) -> tuple[Ensemble, dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mask_np = np.isfinite(ivs)
    y_mean = np.nanmean(ivs, axis=0)
    y_std = np.nanstd(ivs, axis=0) + 1e-6
    y_np = np.where(mask_np, (ivs - y_mean) / y_std, 0.0)
    feats = torch.as_tensor(to_features(params), dtype=torch.float32)
    x = normalise_features(feats).to(device)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_np, dtype=torch.float32, device=device)
    n_val = max(1, int(len(x) * val_frac))
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(device)
    val, tr = perm[:n_val], perm[n_val:]
    history = {"val_rmse_volpts": [], "seconds": []}

    nets = []
    for m in range(members):
        torch.manual_seed(seed + 1000 * (m + 1))
        net = mlp(width, depth).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-6)
        steps = epochs * (len(tr) // batch + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        t0 = time.perf_counter()
        for ep in range(epochs):
            net.train()
            order = tr[torch.randperm(len(tr), device=device)]
            for i in range(0, len(order), batch):
                idx = order[i : i + batch]
                loss = _masked_mse(net(x[idx]), y[idx], mask[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            if ep == epochs - 1 or ep % 10 == 0:
                net.eval()
                with torch.no_grad():
                    err = (net(x[val]) - y[val]) * torch.as_tensor(y_std, device=device)
                    rmse = torch.sqrt(((err**2) * mask[val]).sum() / mask[val].sum()).item()
                log(f"member {m} epoch {ep:3d} val RMSE {rmse * 100:.4f} vol pts")
        history["val_rmse_volpts"].append(rmse * 100)
        history["seconds"].append(time.perf_counter() - t0)
        nets.append(net.eval())

    meta = {"width": width, "depth": depth, "epochs": epochs, "n_train": int(len(tr)),
            "seed": seed} | history  # fmt: skip
    return Ensemble(nets, y_mean, y_std, meta).to(device).eval(), history
