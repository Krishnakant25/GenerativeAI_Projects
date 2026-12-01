# ADR-0005: Neural surrogate for Heston implied-vol surfaces (P8)

Status: accepted (2026-12-02)

## Decision
- **Inputs are the 5 Heston parameters only.** Heston implied vol as a function of
  k = ln(K/F) and T does not depend on r or q (they only move the forward). Verified by
  `test_heston_iv_in_log_forward_moneyness_is_rate_independent`.
- **Output grid** 8 maturities (18 days to 2 years) x 11 strikes at k = z * 0.2 * sqrt(T),
  z in [-2.5, 1.5], so each maturity spans a comparable slice of the distribution.
- **Prior**: vols sqrt(v0), sqrt(theta) uniform in [7%, 50%], kappa [0.5, 8], xi [0.1, 1.5],
  rho [-0.95, 0.3], Feller ratio xi^2/(2 kappa theta) <= 10 (where the COS generator is
  accurate to < 1e-7). Outside it, `in_range` is False and callers must fall back.
- **Data**: 1M surfaces from a Rust port of the COS pricer + IV inversion (~10 min on 12
  cores). Unresolvable quotes are NaN and masked in the loss, not dropped (dropping whole
  surfaces would bias the prior toward high vol).
- **Model**: deep ensemble of 5 MLPs (5 -> 4 x 512 SiLU -> 88), AdamW, one-cycle LR peak
  1e-3, 80 epochs (~2.5 min per member on an RTX 2060). Peak 2e-3 left one member 3x worse
  on two separate runs; 1e-3 fixed it.
- **Calibration**: warm start from a cached 20k-surface lookup, then batched
  Levenberg-Marquardt from 4 starts. Jacobian by central differences in one batched forward
  pass (4 ms) rather than forward-mode autodiff (25 ms, many small kernels).

## Result vs spec (experiments/out/p8_surrogate.md)
| Criterion | Spec | Result |
|---|---|---|
| Mean IV error | < 0.1 vol pt | **0.0069** (pass) |
| Max IV error | < 0.5 vol pt | **0.73** (fail; p99.9 = 0.137; worst at rho ~ -0.95, 2y far-OTM call) |
| Calibration speed vs P6 | >= 100x | **79-89x** with 4 starts (fail). 2 starts reach ~117x but 1 in 40 surfaces lands in a local minimum (0.52 vol-pt fit), so not adopted |
| Out-of-range flagged | yes | yes (tested) |
| Uncertainty | (not in spec) | ensemble spread vs actual error: Spearman 0.85 |

The thresholds are not relaxed to make the result pass. The surrogate's calibrated
surfaces re-price to a median 0.0035 vol-pt RMSE (worst 0.022), so the practical gap is
small; the classical calibrator remains the reference for exactness.

## Bug found by this phase
Both IV solvers "converged" at their starting guess for prices below the absolute
tolerance (e.g. 2.5e-14), producing fake labels (0.025). They now return NaN when the time
value is below 1e-12 x max(S, K).
