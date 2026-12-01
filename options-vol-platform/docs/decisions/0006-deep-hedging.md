# ADR-0006: Deep hedging setup and the fair comparison (P9)

Status: accepted (2026-12-02)

## Decision
- **Problem**: short one 30-day ATM call under Heston (v0 = theta = 0.04, kappa 2, xi 0.6,
  rho -0.7), hedged with the stock only at 30 daily dates, proportional costs
  {0, 5 bp, 20 bp}, r = q = 0. Stock-only hedging under Heston is an incomplete market.
- **Policy**: one MLP shared across dates (4 -> 3 x 64 SiLU -> 1) seeing log(S/K), time
  left, sqrt(v_t) and the previous holding (needed only because of costs).
- **Objective**: CVaR 95% of the hedging loss via Rockafellar-Uryasev (learned quantile w),
  computed in torch exactly as `hedge_loss` computes it in NumPy.
- **Fairness rules** (spec): identical 200k held-out paths, identical costs, identical
  risk measure for every strategy. Baselines: no hedge; BS delta at the option's implied
  vol; BS delta at sqrt(v_t), which uses the same state information as the network.
- **No target outcome** was set in advance.

## Result (experiments/out/p9_deep_hedging.md)
CVaR95 of the loss (premium the desk would need), lower is better:

| cost | no hedge | BS @ IV | BS @ sqrt(v_t) | deep |
|---|---|---|---|---|
| 0 | 9.74 | 3.69 | 3.58 | **3.51** |
| 5 bp | 9.74 | 3.88 | 3.72 | **3.65** |
| 20 bp | 9.74 | 4.45 | 4.19 | **4.03** |

The deep hedger wins on CVaR95 at every cost, by 2-4% against the information-matched
delta hedge and 5-9% against the implied-vol delta hedge, and the margin grows with cost
because it learns to trade less (turnover 1.45 vs 2.17 at 20 bp). It has a higher standard
deviation (0.71 vs 0.59): it was trained to cut the tail, not the variance.

## Open
Bootstrap confidence intervals for the CVaR differences are not computed yet.
