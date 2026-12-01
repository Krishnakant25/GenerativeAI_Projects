"""Deep hedging (Buehler, Gonon, Teichmann, Wood 2019).

A small network chooses the hedge at every date from the state the desk observes:
    log(S_t / K), time left / T, sqrt(v_t), previous holding delta_{t-1}
The previous holding matters only because of transaction costs: with costs, the optimal
policy has a "no-trade band" and the network must know where it currently stands.

Training minimises CVaR_alpha of the hedging loss directly, using the Rockafellar-Uryasev
form   CVaR_alpha(L) = min_w  w + E[(L - w)^+] / (1 - alpha),
with w (the alpha-quantile) learned alongside the network. The loss is computed exactly as
in `core.hedge_loss`, but in torch so gradients flow through every trading decision.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from volplatform.hedging.core import HedgeSetup, Paths


class HedgePolicy(nn.Module):
    def __init__(self, width: int = 64, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = 4
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, S, v, setup: HedgeSetup) -> torch.Tensor:
        """S, v: (n, n_steps + 1) tensors -> holdings (n, n_steps)."""
        n, steps = S.shape[0], setup.n_steps
        prev = torch.zeros(n, device=S.device)
        out = []
        for i in range(steps):
            tau = 1.0 - i / steps
            x = torch.stack([
                torch.log(S[:, i] / setup.K),
                torch.full((n,), tau, device=S.device),
                torch.sqrt(v[:, i].clamp_min(1e-8)),
                prev,
            ], dim=1)  # fmt: skip
            d = self.net(x).squeeze(1)
            out.append(d)
            prev = d
        return torch.stack(out, dim=1)


def torch_loss(S, deltas, setup: HedgeSetup) -> torch.Tensor:
    payoff = (S[:, -1] - setup.K).clamp_min(0.0)
    gains = (deltas * (S[:, 1:] - S[:, :-1])).sum(1)
    prev = torch.cat([torch.zeros_like(deltas[:, :1]), deltas[:, :-1]], dim=1)
    trading = ((deltas - prev).abs() * S[:, :-1]).sum(1) + deltas[:, -1].abs() * S[:, -1]
    return payoff - gains + setup.cost * trading


def train_deep_hedger(
    setup: HedgeSetup,
    train: Paths,
    alpha: float = 0.95,
    iters: int = 3000,
    batch: int = 8192,
    lr: float = 1e-3,
    device: str | None = None,
    seed: int = 0,
    log=print,
) -> tuple[HedgePolicy, dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    S = torch.as_tensor(train.S, dtype=torch.float32, device=device)
    v = torch.as_tensor(train.v, dtype=torch.float32, device=device)
    policy = HedgePolicy().to(device)
    # Start w at the unhedged CVaR scale so early steps are informative.
    w = torch.tensor(setup.model_price(), device=device, requires_grad=True)
    opt = torch.optim.Adam([*policy.parameters(), w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.perf_counter()
    hist = []
    for it in range(iters):
        idx = torch.randint(0, len(S), (batch,), generator=gen).to(device)
        L = torch_loss(S[idx], policy(S[idx], v[idx], setup), setup)
        obj = w + (L - w).clamp_min(0.0).mean() / (1 - alpha)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == iters - 1:
            hist.append(float(obj))
            log(f"iter {it:5d}  CVaR{alpha:.0%} objective {float(obj):.4f}")
    info = {"seconds": time.perf_counter() - t0, "objective": hist, "w": float(w)}
    return policy.eval(), info


@torch.no_grad()
def deep_hedge(policy: HedgePolicy, paths: Paths, setup: HedgeSetup) -> np.ndarray:
    dev = next(policy.parameters()).device
    out = []
    for i in range(0, len(paths.S), 65536):
        S = torch.as_tensor(paths.S[i : i + 65536], dtype=torch.float32, device=dev)
        v = torch.as_tensor(paths.v[i : i + 65536], dtype=torch.float32, device=dev)
        out.append(policy(S, v, setup).cpu().numpy())
    return np.concatenate(out).astype(float)
