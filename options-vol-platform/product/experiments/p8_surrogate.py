"""P8: generate data, train the surrogate ensemble, and benchmark it against the spec.

    python experiments/p8_surrogate.py generate --n 1000000
    python experiments/p8_surrogate.py train
    python experiments/p8_surrogate.py benchmark

Artifacts go to VOLPLATFORM_MODEL_DIR (default D:\\options-vol-models), outside the repo.
The benchmark report is written to experiments/out/p8_surrogate.md.

Spec (section 7): mean |IV error| < 0.1 vol pt and max < 0.5 vol pt on in-range test grids;
calibration >= 100x faster than the P6 calibrator; out-of-range inputs flagged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from volplatform.surrogate.data import iv_surfaces, load_dataset, model_dir, save_dataset
from volplatform.surrogate.space import K_GRID, NAMES, T_GRID, sample_params

OUT = Path(__file__).parent / "out"
DATA = "surrogate_train.npz"
MODEL = "surrogate_v1"


def generate(n: int, seed: int) -> None:
    t0 = time.perf_counter()
    params = sample_params(n, np.random.default_rng(seed))
    ivs = np.empty((n, K_GRID.size), np.float32)
    for i in range(0, n, 50_000):
        ivs[i : i + 50_000] = iv_surfaces(params[i : i + 50_000])
        print(f"{min(i + 50_000, n):>9,} / {n:,}  {time.perf_counter() - t0:6.0f}s", flush=True)
    save_dataset(model_dir() / DATA, params, ivs)
    print(f"finite share {np.isfinite(ivs).mean():.4f}; {time.perf_counter() - t0:.0f}s total")


def train(members: int, epochs: int, lr: float) -> None:
    from volplatform.surrogate.train import train_ensemble

    params, ivs = load_dataset(model_dir() / DATA)
    ens, hist = train_ensemble(params, ivs, members=members, epochs=epochs, lr=lr)
    ens.save(model_dir() / MODEL)
    print(hist)


def _chain_from_grid(iv_row: np.ndarray) -> pd.DataFrame:
    """The same quotes the surrogate sees, as a P6 chain (S=100, r=q=0, so F=S)."""
    from volplatform.pricing import bs_price

    rows = []
    for i, T in enumerate(T_GRID):
        for j, k in enumerate(K_GRID[i]):
            iv = iv_row[i * K_GRID.shape[1] + j]
            if not np.isfinite(iv):
                continue
            kind = "call" if k >= 0 else "put"
            K = 100 * np.exp(k)
            rows.append(dict(T=T, strike=K, option_type=kind, iv=iv, r=0.0, q=0.0, spot=100.0,
                             mid=bs_price(100.0, K, T, 0.0, 0.0, iv, kind)))  # fmt: skip
    return pd.DataFrame(rows)


def benchmark(n_test: int, n_cal: int) -> None:
    import torch

    from volplatform.calibration import calibrate_heston
    from volplatform.surrogate.calibrate import calibrate_surrogate
    from volplatform.surrogate.model import Ensemble

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ens = Ensemble.load(model_dir() / MODEL, device=dev)
    lines = [f"# P8 neural surrogate benchmark\n\nEnsemble: {ens.meta}\n"]

    # 1. Accuracy on a fresh test set (seed never used for training).
    params = sample_params(n_test, np.random.default_rng(987654))
    truth = iv_surfaces(params)
    t0 = time.perf_counter()
    pred = ens.predict(params)
    t_pred = time.perf_counter() - t0
    ok = np.isfinite(truth)
    err = np.abs(pred.iv - truth) * 100
    e = err[ok]
    per_T = [
        np.nanmean(np.where(ok, err, np.nan).reshape(-1, *K_GRID.shape)[:, i]) for i in range(8)
    ]
    worst = np.unravel_index(np.nanargmax(np.where(ok, err, np.nan)), err.shape)
    # Does ensemble spread track the actual error? (rank correlation per surface)
    surf_err = np.nanmean(np.where(ok, err, np.nan), axis=1)
    surf_std = np.nanmean(np.where(ok, pred.std * 100, np.nan), axis=1)
    rho_unc = pd.Series(surf_err).corr(pd.Series(surf_std), method="spearman")
    lines += [
        "## Accuracy on 5,000+ unseen in-range surfaces (vol points)\n",
        f"- mean |error| **{e.mean():.4f}** (spec < 0.1)",
        f"- median {np.median(e):.4f}; p99 {np.quantile(e, 0.99):.4f}; p99.9 "
        f"{np.quantile(e, 0.999):.4f}; max **{e.max():.4f}** (spec < 0.5)",
        f"- worst point: params {dict(zip(NAMES, np.round(params[worst[0]], 4), strict=True))}, "
        f"T={T_GRID[worst[1] // 11]}, k={K_GRID.ravel()[worst[1]]:.3f}",
        f"- mean error by maturity: {dict(zip(T_GRID.tolist(), np.round(per_T, 4), strict=True))}",
        f"- Spearman(ensemble spread, actual error) across surfaces: {rho_unc:.3f}",
        f"- batch prediction: {n_test:,} surfaces in {t_pred * 1000:.0f} ms on {dev}\n",
    ]

    # 2. Calibration speed and quality vs P6 on the same quotes.
    rng = np.random.default_rng(42)
    cal_params = sample_params(n_cal, rng)
    cal_truth = iv_surfaces(cal_params)
    # Each method timed in its own loop (steady state): interleaving a 4 s CPU-bound P6 run
    # before every surrogate call measurably slows the surrogate (GPU clocks, caches).
    p6_fits = [calibrate_heston(_chain_from_grid(t)) for t in cal_truth]
    timings = {}
    for d in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        e_d = Ensemble.load(model_dir() / MODEL, device=d)
        calibrate_surrogate(cal_truth[0], e_d)  # warm-up: builds the lookup cache
        timings[d] = [calibrate_surrogate(t, e_d) for t in cal_truth]
    fits = timings[dev]
    rows = []
    for p_true, target, sf, p6 in zip(cal_params, cal_truth, fits, p6_fits, strict=True):
        sur_iv = iv_surfaces(sf.params[None])[0]  # re-price the surrogate's answer exactly
        m = np.isfinite(target) & np.isfinite(sur_iv)
        rows.append(dict(
            sur_secs=sf.seconds, p6_secs=p6.seconds,
            sur_rmse=np.sqrt(np.mean((sur_iv[m] - target[m]) ** 2)) * 100,
            p6_rmse=p6.iv_rmse * 100, sur_in_range=sf.in_range,
            sur_v0_err=abs(sf.params[0] - p_true[0]) / p_true[0],
            sur_rho_err=abs(sf.params[4] - p_true[4]),
        ))  # fmt: skip
    df = pd.DataFrame(rows)
    p6_med = df.p6_secs.median()
    speed_lines = [
        f"  - {d}: median {np.median([f.seconds for f in fs]) * 1000:.0f} ms, p90 "
        f"{np.quantile([f.seconds for f in fs], 0.9) * 1000:.0f} ms, speedup "
        f"**{p6_med / np.median([f.seconds for f in fs]):.0f}x**"
        for d, fs in timings.items()
    ]
    lines += [
        f"## Calibration on {n_cal} synthetic surfaces (same quotes for both methods)\n",
        f"- P6 classical: median {p6_med:.2f} s. Surrogate (each timed in its own loop; spec "
        ">= 100x):",
        *speed_lines,
        f"- fit RMSE (exact re-pricing of each method's answer), median: surrogate "
        f"{df.sur_rmse.median():.4f} vol pts, P6 {df.p6_rmse.median():.4f} vol pts; worst: "
        f"surrogate {df.sur_rmse.max():.4f}, P6 {df.p6_rmse.max():.4f}",
        f"- surrogate answers inside the training range: {df.sur_in_range.mean():.0%}",
        f"- surrogate v0 relative error median {df.sur_v0_err.median():.3%}; "
        f"rho abs error median {df.sur_rho_err.median():.4f}\n",
        "## Out-of-distribution flagging\n",
        "- `Prediction.in_range` / `SurrogateFit.in_range` are False outside the prior box or",
        "  above the Feller cap (tested in tests/surrogate).\n",
        "## All calibration runs\n",
        df.to_markdown(floatfmt=".4f"),
        "",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "p8_surrogate.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=1_000_000)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--members", type=int, default=5)
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--lr", type=float, default=1e-3)
    b = sub.add_parser("benchmark")
    b.add_argument("--n-test", type=int, default=10_000)
    b.add_argument("--n-cal", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.n, a.seed)
    elif a.cmd == "train":
        train(a.members, a.epochs, a.lr)
    else:
        benchmark(a.n_test, a.n_cal)
