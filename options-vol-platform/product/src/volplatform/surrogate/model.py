"""Deep-ensemble MLP surrogate: Heston parameters -> implied-vol grid.

Each member is an MLP on normalised features (box mapped to [-1, 1]) predicting the
standardised IV grid. The ensemble mean is the prediction; the spread across members is an
uncertainty estimate (Lakshminarayanan et al. 2017): members agree where the training data
is dense and disagree where it is not. Inputs outside the prior box are flagged separately,
because an ensemble can be confidently wrong far from its data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from volplatform.surrogate.space import FEATURE_HI, FEATURE_LO, N_OUT, in_range, to_features

_LO = torch.tensor(FEATURE_LO, dtype=torch.float32)
_HI = torch.tensor(FEATURE_HI, dtype=torch.float32)


def mlp(width: int = 512, depth: int = 4) -> nn.Sequential:
    layers: list[nn.Module] = []
    d_in = 5
    for _ in range(depth):
        layers += [nn.Linear(d_in, width), nn.SiLU()]
        d_in = width
    layers.append(nn.Linear(d_in, N_OUT))
    return nn.Sequential(*layers)


def normalise_features(f: torch.Tensor) -> torch.Tensor:
    lo, hi = _LO.to(f.device), _HI.to(f.device)
    return 2 * (f - lo) / (hi - lo) - 1


def features_t(params: torch.Tensor) -> torch.Tensor:
    """Differentiable version of space.to_features (sqrt of the two variances)."""
    return torch.stack(
        [params[:, 0].clamp_min(1e-12).sqrt(), params[:, 1],
         params[:, 2].clamp_min(1e-12).sqrt(), params[:, 3], params[:, 4]], dim=1,
    )  # fmt: skip


class Ensemble(nn.Module):
    def __init__(self, members: list[nn.Module], y_mean: np.ndarray, y_std: np.ndarray,
                 meta: dict | None = None):  # fmt: skip
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))
        self.meta = meta or {}

    def forward_all(self, params: torch.Tensor) -> torch.Tensor:
        """(n, 5) params -> (members, n, 88) implied vols. Differentiable in params."""
        x = normalise_features(features_t(params))
        return torch.stack([m(x) for m in self.members]) * self.y_std + self.y_mean

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        return self.forward_all(params).mean(0)

    @torch.no_grad()
    def predict(self, params: np.ndarray) -> Prediction:
        p = np.atleast_2d(np.asarray(params, float))
        dev = self.y_mean.device
        all_ = self.forward_all(torch.as_tensor(p, dtype=torch.float32, device=dev)).cpu().numpy()
        return Prediction(all_.mean(0), all_.std(0), in_range(p))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "ensemble.pt")
        meta = self.meta | {"members": len(self.members)}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> Ensemble:
        meta = json.loads((folder / "meta.json").read_text())
        width, depth = meta.get("width", 512), meta.get("depth", 4)
        ens = cls([mlp(width, depth) for _ in range(meta["members"])], np.zeros(N_OUT),
                  np.ones(N_OUT), meta)  # fmt: skip
        ens.load_state_dict(torch.load(folder / "ensemble.pt", map_location=device))
        return ens.to(device).eval()


@dataclass(frozen=True)
class Prediction:
    iv: np.ndarray  # (n, 88) ensemble mean
    std: np.ndarray  # (n, 88) spread across members
    in_range: np.ndarray  # (n,) inside the training distribution


def features_np(params: np.ndarray) -> np.ndarray:
    return to_features(params)
