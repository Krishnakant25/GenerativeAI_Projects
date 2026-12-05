# Options Vol Platform — notes for Claude

## Current state (2026-12-06)
Parts 1-3 done: P0-P4 quant core, collector, P5-P7 data/calibration/surfaces, P8 neural
surrogate (ADR-0005), P9 deep hedging (ADR-0006). Rust core, OCaml payoff DSL. P13 dropped.
P10 risk engine, P11 service (ADR-0007, docs/service.md) and P12 copilot (ADR-0008) done.
The product is complete except optional P14. Next: the client engagement (E0-E5), run live. Docker Desktop is installed but its engine was not running on
2026-12-05; the image is verified by the CI docker job. Models and the 1M-surface
dataset live in VOLPLATFORM_MODEL_DIR (default D:\options-vol-models), outside the repo;
regenerate with experiments/p8_surrogate.py generate/train.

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
- P8 surrogate: mean IV error 0.0069 vol pt (spec < 0.1, pass); max 0.73 (spec < 0.5, FAIL,
  rho ~ -0.95 corner); calibration 79-89x faster than P6 with 4 LM starts (spec 100x, FAIL;
  2 starts hit ~117x but 1/40 fits lands in a local minimum, so rejected). Thresholds were
  not relaxed. Ensemble spread tracks error (Spearman 0.85).
- Both IV solvers used to "converge" at the start guess for prices below the absolute
  tolerance (fake 0.025 labels); now NaN below time value 1e-12 * max(S, K).
- P9: deep hedge has the lowest CVaR95 at 0/5/20 bp costs (2-4% vs info-matched delta,
  5-9% vs implied-vol delta), by trading less; higher std. CVaR CIs not bootstrapped yet.
- P10 attribution is first-order + gamma + theta; on a -1.5% / +2 vol-pt day the residual
  was ~6% (missing vanna/volga cross terms). Sticky-strike vol dynamics by design.
- P11: SSVI used to extrapolate total variance past the fitted maturities (ATM vol 491% at
  T -> 0); now flat outside. Every API call goes through Platform.execute (validated +
  hash-chained audit). Without API keys the service only answers Host = localhost.
- P12 copilot (qwen2.5:7b, local): two deterministic guards (input provenance before a tool
  runs, output faithfulness after) give 100% numeric faithfulness. Correct behaviour 76% dev
  / 83% held-out (targets 80% / 75%). Prompt examples became defaults (v2 regression).
  The eval runs ~6 min dev + 2 min held-out on the RTX 2060; needs Ollama running.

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
.venv/Scripts/volplatform-service serve           # API + UI on http://127.0.0.1:8000
.venv/Scripts/python experiments/p12_copilot_eval.py [--holdout]   # copilot eval (Ollama)
.venv/Scripts/python scripts/collect_snapshot.py --underlyings ^SPX SPY
```
