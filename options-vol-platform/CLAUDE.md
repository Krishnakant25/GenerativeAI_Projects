# Options Vol Platform — notes for Claude

## Current state (2026-12-01; Parts 1-2 pushed to GitHub in 12 commits)
Parts 1-2 done: P0-P4 quant core, collector, P5 store + chain builder, P6 Heston calibration,
P7 SVI/SSVI surfaces + cleaning. Rust core (volcore), OCaml payoff DSL + arbitrage checker.
P13 dropped (ADR-0004). Next: P8 neural surrogate, P9 deep hedging (Part 3).

## Findings worth keeping (2026-11-29)
- COS Heston pricer: accuracy depends on the Feller ratio xi^2/(2 kappa theta); adaptive
  terms/width give < 1e-7 for ratio <= 10 and < 1e-6 at ratio 56 (vs quad, itself 1e-10 of
  QuantLib). Calibration searches with COS, reports with quad.
- Calibration is stable with dense expiries (< 1.5% parameter error at 1% noise); with only
  30/60-day expiries kappa is off 6-11% and theta 2.5-4% even without noise.
- One bad quote used to move the parity forward and shift a whole expiry's IVs (49 shifted
  from 12 bad quotes). Fixed with a repeated-median (Siegel) fit; now F moves < 0.001.
- Parity-implied rates are noise for short T (real SPY: -41% at 5 days): DF is estimated only
  from 30 days and inside [-1%, 15%]; otherwise DF comes from the rate and only F is fitted.
- Real SPY (Sunday snapshot, American): long-dated parity rates 0.5-0.9% (early-exercise
  premium in puts); SVI slices show butterfly arbitrage in 16/23; Heston hits bounds
  (kappa 15, xi 2.8) with 4.2 vol-pt RMSE: it cannot fit steep short-dated smiles.
  ^SPX weekend quotes have blank bids, so no parity at all; weekday data needed.

## Working method (changed 2026-11-29)
Krishna asked to build the whole product in one go, with Claude writing the code, and to
discuss it at the end. Explanations go in chat, not lesson files. The engagement (E0–E5) is
deferred until the product is done and is then run live; its event script stays hidden.

## Rules
- **Commits (changed 2026-12-01):** Krishna asked for commits to
  `github.com/Krishnakant25/GenerativeAI_Projects` (this project is the `options-vol-platform/`
  folder of that monorepo). Commit one logical piece at a time, `type(options-vol): ...`
  messages, and push to `main` as a fast-forward only (never force). Stage explicit paths:
  `options-vol-platform/` and `.github/workflows/options-vol-platform-tests.yml`. Never
  `git add -A`: the repo holds other projects and their uncommitted work, which must stay untouched.
- Every numerical method is tested against an independent reference (closed form, another
  method, QuantLib, or the other backend).
- `product/` never imports or mentions `engagement/` or the client.

## Commands (from product/)
```bash
.venv/Scripts/python -m pytest -q                 # fast suite
.venv/Scripts/python -m pytest -q -m slow         # slow statistical tests
.venv/Scripts/ruff check . && .venv/Scripts/ruff format --check .
.venv/Scripts/maturin develop --release -m rust/volcore/Cargo.toml   # rebuild Rust
(cd rust/volcore && cargo test --release --lib && cargo clippy --release -- -D warnings)
ocaml/build.sh                                    # dune build + test (OPAMROOT=D:\opam, switch volplat)
.venv/Scripts/python scripts/collect_snapshot.py --underlyings ^SPX SPY
```
