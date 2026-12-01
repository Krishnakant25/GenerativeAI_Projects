"""P9: deep hedging vs delta hedging on identical Heston paths, with transaction costs.

For each cost level: train the deep hedger on 200k paths, then evaluate every strategy on
the SAME 200k held-out paths with the SAME cost and the SAME risk measure (CVaR 95%).
The spec sets no target outcome: the comparison is reported whichever way it falls.

Run: python experiments/p9_deep_hedging.py   (report: experiments/out/p9_deep_hedging.md)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from volplatform.hedging import (
    HedgeSetup,
    bs_delta_hedge,
    bs_delta_hedge_local_vol,
    hedge_loss,
    no_hedge,
    simulate,
    summary,
)
from volplatform.hedging.deep import deep_hedge, train_deep_hedger
from volplatform.models import HestonParams

PARAMS = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7)
COSTS = (0.0, 0.0005, 0.002)
OUT = Path(__file__).parent / "out"


def main() -> None:
    rows, notes = [], []
    for cost in COSTS:
        setup = HedgeSetup(PARAMS, cost=cost)
        train = simulate(setup, 200_000, seed=100)
        test = simulate(setup, 200_000, seed=200)  # identical for every strategy
        policy, info = train_deep_hedger(setup, train, iters=4000)
        strategies = {
            "no hedge": no_hedge(test, setup),
            "BS delta @ implied vol": bs_delta_hedge(test, setup),
            "BS delta @ sqrt(v_t)": bs_delta_hedge_local_vol(test, setup),
            "deep hedge (CVaR95)": deep_hedge(policy, test, setup),
        }
        for name, d in strategies.items():
            L = hedge_loss(test, d, setup)
            turnover = np.abs(np.diff(np.concatenate([np.zeros((len(d), 1)), d], 1), axis=1))
            rows.append({"cost": cost, "strategy": name, **summary(L),
                         "turnover": float(turnover.sum(1).mean())})  # fmt: skip
        notes.append(f"cost {cost}: model price {setup.model_price():.4f}, implied vol "
                     f"{setup.implied_vol():.4f}, training {info['seconds']:.0f}s")  # fmt: skip
        print(pd.DataFrame(rows).tail(4).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    text = (
        "# P9 deep hedging vs delta hedging\n\n"
        f"Short 30-day ATM call, Heston {PARAMS}, 30 daily rebalances, r = q = 0.\n"
        "All strategies evaluated on the same 200,000 held-out paths per cost level.\n"
        "Loss = payoff - hedge gains + costs. Lower CVaR95 = less premium needed.\n\n"
        + df.to_markdown(index=False, floatfmt=".4f")
        + "\n\n"
        + "\n".join(f"- {n}" for n in notes)
        + "\n"
    )
    (OUT / "p9_deep_hedging.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
