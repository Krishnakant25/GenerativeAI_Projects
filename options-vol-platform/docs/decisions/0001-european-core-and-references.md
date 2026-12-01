# ADR-0001: European-only pricing core, ^SPX as the US target, QuantLib as a test reference

Status: accepted (2026-10-24 design; recorded 2026-11-29)

## Context
The maths in P1–P8 (Black-Scholes, Fourier pricing, QE simulation, calibration) assumes
European exercise. SPY options are American; ^SPX, NIFTY and BANKNIFTY options are European
and cash-settled.

## Decision
- The core prices European options only. ^SPX is the primary US calibration dataset; SPY is
  collected and used only to study early exercise.
- QuantLib is a dev/test dependency, never a runtime one. It is the independent reference for
  Black-Scholes (agreement < 1e-8) and analytic Heston (< 1e-6).
- Units: continuous `r` and `q`; `T` in years; vega and rho per 1.00; theta per year.

## Consequences
American pricing (binomial/LSM) is out of scope. Comparing SPY to the model will show an
early-exercise premium, which is reported, not modelled.
