"""P6 instability study: does Heston calibration give stable parameters?

Fit the same synthetic surface (known true parameters) from three starting points, with
several noise draws, on a dense set of expiries (2 weeks to 1 year) and a sparse one
(30 and 60 days only). Report parameter error and fit quality per scenario.

The fit is judged in vol points; parameters are compared only where the data can identify
them. See out/p6_instability.md for the measured result and CLAUDE.md for the finding.

Run: python experiments/p6_instability.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from volplatform.calibration import calibrate_heston
from volplatform.data.chain import build_chain
from volplatform.data.synthetic import synthetic_snapshot
from volplatform.models import HestonParams

TRUE = HestonParams(v0=0.03, kappa=2.5, theta=0.045, xi=0.6, rho=-0.7)
NAMES = ("v0", "kappa", "theta", "xi", "rho")
STARTS = ((0.04, 2.0, 0.04, 0.5, -0.6), (0.02, 6.0, 0.03, 1.2, -0.9), (0.06, 0.8, 0.07, 0.4, -0.4))
GRID = [("dense", (14, 30, 60, 91, 182, 365), n) for n in (0.0, 0.005, 0.01)] + [
    ("sparse", (30, 60), n) for n in (0.0, 0.01)
]
OUT = Path(__file__).parent / "out"


def run() -> pd.DataFrame:
    rows = []
    for expiries, days, noise in GRID:
        for seed in range(3 if noise else 1):
            snap = synthetic_snapshot(TRUE, expiry_days=days, noise=noise, seed=seed)
            chain, _ = build_chain(snap)
            for start in STARTS:
                f = calibrate_heston(chain, starts=(start,))
                row = {"expiries": expiries, "noise": noise, "seed": seed, "start": str(start)}
                row |= {k: getattr(f.params, k) for k in NAMES}
                row |= {"rmse_volpts": f.iv_rmse * 100, "secs": f.seconds}
                rows.append(row)
                print(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for key, g in df.groupby(["expiries", "noise"]):
        rel = {k: ((g[k] - getattr(TRUE, k)).abs() / abs(getattr(TRUE, k))).mean() for k in NAMES}
        spread = {f"{k}_spread": g[k].std() / abs(getattr(TRUE, k)) for k in ("kappa", "theta")}
        out[key] = rel | spread | {"rmse_volpts": g["rmse_volpts"].mean()}
    return pd.DataFrame(out).T


def main() -> None:
    df = run()
    summary = summarise(df)
    OUT.mkdir(exist_ok=True)
    text = (
        "# P6 calibration instability\n\n"
        f"True parameters: {TRUE}\n\n"
        "Mean relative parameter error |fit - true| / |true|, spread (std / |true|) for kappa\n"
        "and theta, and mean fit RMSE in vol points:\n\n"
        + summary.to_markdown(floatfmt=".3f")
        + "\n\nAll fits:\n\n"
        + df.to_markdown(index=False, floatfmt=".4f")
        + "\n"
    )
    (OUT / "p6_instability.md").write_text(text, encoding="utf-8")
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
