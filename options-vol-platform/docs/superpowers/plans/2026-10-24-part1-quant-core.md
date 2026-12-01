# Part 1: Quant Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **This project overrides the default:** execution is **coaching** (spec section 2). Krishna writes
> the code; the assistant teaches the lesson first, reviews, and writes code only when asked or
> when Krishna is stuck, with a line-by-line explanation.

**Goal:** A tested, European-option pricing core (Black-Scholes, implied vol, Monte Carlo, Heston)
plus a daily option-chain collector, with a lesson file and a checkpoint for each phase.

**Architecture:** One installable package `volplatform` under `product/`, organised by
responsibility (`pricing/`, `vol/`, `montecarlo/`, `models/`, `data/`). Pure NumPy/SciPy
functions, vectorised over strikes. Every numerical method is tested against an independent
reference: a closed form, another method, or QuantLib (test-only dependency).

**Tech Stack:** Python 3.11, NumPy, SciPy, pandas, pyarrow, yfinance, pytest, ruff, QuantLib (dev only).

**Spec:** `docs/superpowers/specs/2026-10-24-options-vol-platform-design.md`
**Roadmap:** `docs/superpowers/plans/2026-10-24-roadmap.md`

## Global Constraints

- All paths below are relative to `D:\GenAI_udemy\Git_Projects\options-vol-platform\` unless they start with `.github/` (repo root).
- Python 3.11. Ruff line length 100, rules E/F/I/UP/B/SIM. Pytest.
- The core prices **European** options only. Inputs: spot `S`, strike `K`, time to expiry `T` in years, risk-free rate `r` and dividend yield `q` (continuous), volatility `sigma`, `option_type` in `{"call", "put"}`.
- Vega and rho are reported **per 1.00** change (not per 1%). Theta is reported **per year**.
- `product/` never imports or mentions `engagement/` or the client.
- CI runs fast tests only and never assumes a GPU or network. Slow tests carry `@pytest.mark.slow`; network tests carry `@pytest.mark.network`. Both are excluded in CI.
- Market data lives outside the repo, at the path in env var `VOLPLATFORM_DATA_DIR` (default `D:\options-vol-data`).
- Commit only when Krishna asks. Stage only `options-vol-platform/` paths and `.github/workflows/options-vol-platform-tests.yml`. Never `git add -A`; this repo has unrelated uncommitted work.
- Pass thresholds (spec section 7): Monte Carlo and Heston agreement within **3 standard errors**.

## Review Focus

1. **Expiry day (`T` = 0 or tiny).** Black-Scholes returns intrinsic value and finite Greeks; IV returns `nan` rather than crashing. Pinned in Task 2 and Task 3.
2. **Deep out-of-the-money quotes where vega ≈ 0.** The IV solver falls back to bisection instead of diverging, or returns `nan`. Pinned in Task 3.
3. **Quotes that violate no-arbitrage bounds** (below intrinsic, above the spot bound). IV returns `nan`, never a fake number. Pinned in Task 3.
4. **Harsh Heston parameters** (Feller violated, `rho` near ±1, long `T`). The characteristic function stays finite (the "little Heston trap" form), and the QE scheme never produces negative variance. Pinned in Task 6.
5. **Collector failure modes** (network down, empty chain, zero bids, yfinance schema change). Raw rows are stored with flags and never silently dropped; a fetch failure writes nothing partial and exits non-zero. Pinned in Task 4.

## File Structure

```
options-vol-platform/
  CLAUDE.md  PLAN.md  ARCHITECTURE.md  DECISIONS.md  README.md   (Task 1)
  docs/decisions/0001-european-core-and-references.md            (Task 1)
  lessons/00-setup-and-maths-refresher.md                        (Task 1)
  lessons/01-black-scholes-and-greeks.md                         (Task 2)
  lessons/02-implied-volatility.md                               (Task 3)
  lessons/02b-american-exercise-and-spy.md                       (Task 3)
  lessons/03-monte-carlo.md                                      (Task 5)
  lessons/04-heston.md                                           (Task 6)
  product/pyproject.toml                                         (Task 1)
  product/src/volplatform/__init__.py                            (Task 1)
  product/src/volplatform/pricing/black_scholes.py               (Task 2)
  product/src/volplatform/pricing/greeks_fd.py                   (Task 2)
  product/src/volplatform/vol/implied_vol.py                     (Task 3)
  product/src/volplatform/data/schema.py                         (Task 4)
  product/src/volplatform/data/collector.py                      (Task 4)
  product/scripts/collect_snapshot.py                            (Task 4)
  product/src/volplatform/montecarlo/gbm.py                      (Task 5)
  product/experiments/p3_convergence.py                          (Task 5)
  product/src/volplatform/models/heston.py                       (Task 6)
  product/src/volplatform/models/heston_qe.py                    (Task 6)
  product/tests/...                                              (one test file per module)
.github/workflows/options-vol-platform-tests.yml                 (Task 1)
```

Each phase task also adds a **Checkpoint** section at the end of its lesson file: the two-minute
explanation and the likely interview follow-ups.

---

### Task 1: P0 Scaffold

**Files:**
- Create: `CLAUDE.md`, `PLAN.md` (points to the roadmap), `ARCHITECTURE.md`, `DECISIONS.md`, `README.md`
- Create: `docs/decisions/0001-european-core-and-references.md`
- Create: `lessons/00-setup-and-maths-refresher.md`
- Create: `product/pyproject.toml`, `product/src/volplatform/__init__.py`, `product/tests/test_smoke.py`
- Create: `.github/workflows/options-vol-platform-tests.yml`

**Interfaces:**
- Produces: installable package `volplatform` (`pip install -e "product[dev]"`) exposing `__version__ = "0.1.0"`; pytest markers `slow` and `network` registered in `pyproject.toml`.

- [ ] **Step 1: Lesson.** The assistant writes `lessons/00-setup-and-maths-refresher.md`: the normal distribution and its CDF, log-returns, compounding, present value, expectation, and what Brownian motion is in plain terms. Krishna reads it and asks questions.
- [ ] **Step 2: Ready check.** Krishna answers in his own words: why use log-returns; what `e^{-rT}` does; what "the expected value under a distribution" means.
- [ ] **Step 3: Write the failing smoke test** in `product/tests/test_smoke.py`:

```python
import volplatform

def test_package_imports_and_has_version():
    assert volplatform.__version__ == "0.1.0"
```

- [ ] **Step 4: Run it to verify it fails.** Run `pytest product/tests/test_smoke.py -v`. Expected: FAIL with `ModuleNotFoundError: No module named 'volplatform'`.
- [ ] **Step 5: Create `product/pyproject.toml`** (src layout; dependencies `numpy`, `scipy`, `pandas`, `pyarrow`, `yfinance`; `dev` extra `pytest`, `ruff`, `QuantLib`; ruff config per Global Constraints; pytest `markers = ["slow: long-running", "network: needs internet"]` and `addopts = "-m 'not slow and not network'"`). Create `__init__.py` with `__version__`. Create a venv at `product/.venv` and run `pip install -e "product[dev]"`.
- [ ] **Step 6: Run the test to verify it passes.** Run `pytest product/tests -v`. Expected: PASS. Run `ruff check product`. Expected: no errors.
- [ ] **Step 7: Write the docs.** `CLAUDE.md` (current state, commands, the commit rule, the coaching method); `ARCHITECTURE.md` (product/engagement boundary rule from spec section 6); `DECISIONS.md` index; ADR-0001 records two decisions: the European-only core with ^SPX as the US calibration target, and QuantLib as a test-only reference. `.gitignore` covers `.venv/`, `__pycache__/`, `*.parquet`.
- [ ] **Step 8: Write the CI workflow**, modelled on `causal-engine-tests.yml`: paths filter `options-vol-platform/**` and its own file; `working-directory: options-vol-platform/product`; Python 3.11; `pip install -e ".[dev]"`; `ruff check .`; `pytest -v -rs`.
- [ ] **Step 9: Commit** (when Krishna asks):

```bash
git add options-vol-platform/ .github/workflows/options-vol-platform-tests.yml
git commit -m "feat(options-vol): P0 scaffold, ADR-0001, CI"
```

---

### Task 2: P1 Black-Scholes and Greeks

**Files:**
- Create: `lessons/01-black-scholes-and-greeks.md`
- Create: `product/src/volplatform/pricing/__init__.py`, `black_scholes.py`, `greeks_fd.py`
- Test: `product/tests/pricing/test_black_scholes.py`, `product/tests/pricing/test_greeks.py`

**Interfaces:**
- Produces:
  - `bs_price(S, K, T, r, q, sigma, option_type: str) -> np.ndarray | float`, vectorised over `K` and `sigma`.
  - `@dataclass(frozen=True) class Greeks: delta, gamma, vega, theta, rho` (each `float | np.ndarray`).
  - `bs_greeks(S, K, T, r, q, sigma, option_type: str) -> Greeks` (closed form).
  - `fd_greeks(S, K, T, r, q, sigma, option_type: str, h: float = 1e-4) -> Greeks` (central differences on `bs_price`).
  - `_d1_d2(S, K, T, r, q, sigma) -> tuple` (internal; reused by `implied_vol`).

- [ ] **Step 1: Lesson.** The assistant writes lesson 01: the replication argument and why the drift `mu` disappears; deriving the formula through the risk-neutral expectation; `d1` and `d2`; put-call parity; deriving delta, gamma and vega by hand; what each Greek means to a trader.
- [ ] **Step 2: Ready check.** Krishna explains why `mu` doesn't appear in the price, derives put-call parity on paper, and says what gamma tells a hedger.
- [ ] **Step 3: Write failing tests** in `test_black_scholes.py`:

```python
def test_atm_reference_values():
    assert bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call") == pytest.approx(10.450583572, abs=1e-6)
    assert bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "put") == pytest.approx(5.573526022, abs=1e-6)

def test_hull_textbook_example():  # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.2, "call") == pytest.approx(4.7594, abs=1e-4)
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.2, "put") == pytest.approx(0.8086, abs=1e-4)

def test_put_call_parity_with_dividends():
    K = np.linspace(50, 150, 21)
    c = bs_price(100, K, 0.7, 0.03, 0.015, 0.25, "call")
    p = bs_price(100, K, 0.7, 0.03, 0.015, 0.25, "put")
    assert np.allclose(c - p, 100 * np.exp(-0.015 * 0.7) - K * np.exp(-0.03 * 0.7), atol=1e-10)

def test_expiry_returns_intrinsic():                      # Review Focus 1
    assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == pytest.approx(5.0)
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == pytest.approx(0.0)

def test_matches_quantlib():  # build a ql.EuropeanOption with ql.AnalyticEuropeanEngine over a grid of K, T, sigma
    ...  # assert abs diff < 1e-8 at every grid point
```

  And in `test_greeks.py`:

```python
def test_atm_closed_form_greeks():
    g = bs_greeks(100, 100, 1.0, 0.05, 0.0, 0.2, "call")
    assert g.delta == pytest.approx(0.636831, abs=1e-6)
    assert g.gamma == pytest.approx(0.018762, abs=1e-6)
    assert g.vega == pytest.approx(37.5240, abs=1e-4)

def test_closed_form_matches_finite_differences():  # grid over K, T, sigma, both option types
    ...  # every field of bs_greeks within 1e-4 relative of fd_greeks

def test_greeks_finite_at_expiry():                       # Review Focus 1
    g = bs_greeks(100, 100, 0.0, 0.05, 0.0, 0.2, "call")
    assert all(np.isfinite(v) for v in (g.delta, g.gamma, g.vega, g.theta, g.rho))
```

- [ ] **Step 4: Run them to verify they fail.** Run `pytest product/tests/pricing -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 5: Implement** `bs_price`, `_d1_d2`, `bs_greeks` in `black_scholes.py` and `fd_greeks` in `greeks_fd.py`. Use `scipy.special.ndtr` for the normal CDF. When `T <= 0`, return intrinsic value, delta 0 or ±1 (0.5 exactly at-the-money), and zero for the other Greeks.
- [ ] **Step 6: Run the tests to verify they pass.** Run `pytest product/tests/pricing -v`. Expected: all PASS.
- [ ] **Step 7: Checkpoint.** Add the Checkpoint section to lesson 01. Krishna gives the two-minute explanation out loud or in writing.
- [ ] **Step 8: Commit** (when asked): `git add options-vol-platform/` then `git commit -m "feat(options-vol): P1 Black-Scholes price and Greeks"`.

---

### Task 3: P2 Implied volatility (and the SPY American-exercise lesson)

**Files:**
- Create: `lessons/02-implied-volatility.md`, `lessons/02b-american-exercise-and-spy.md`
- Create: `product/src/volplatform/vol/__init__.py`, `implied_vol.py`
- Test: `product/tests/vol/test_implied_vol.py`

**Interfaces:**
- Consumes: `bs_price`, `bs_greeks` from Task 2.
- Produces: `implied_vol(price, S, K, T, r, q, option_type: str, tol: float = 1e-10, max_iter: int = 100) -> float` returning `nan` for unsolvable inputs; `implied_vol_vec(prices, S, K, T, r, q, option_type) -> np.ndarray`, the same, element-wise.

- [ ] **Step 1: Lesson.** Lesson 02 covers: IV as the inverse of the price map; why that inverse exists (price is monotone in sigma); Newton's method and why it fails when vega is near 0; bisection as a safe fallback; no-arbitrage price bounds; why real markets show a smile. Lesson 02b covers: American versus European exercise, why SPY options can be exercised early around dividends, and why this project calibrates to ^SPX.
- [ ] **Step 2: Ready check.** Krishna states the call price bounds, explains why Newton can diverge for deep out-of-the-money options, and explains why ^SPX and not SPY.
- [ ] **Step 3: Write failing tests:**

```python
def test_round_trip_over_grid():
    # sigma in [0.05, 1.0], K in [50, 150], T in [0.05, 2.0], both option types; skip prices < 1e-8
    ...  # implied_vol(bs_price(...)) == sigma within 1e-6

def test_deep_otm_low_vega_uses_fallback():               # Review Focus 2
    p = bs_price(100, 250, 0.1, 0.02, 0.0, 0.6, "call")
    assert implied_vol(p, 100, 250, 0.1, 0.02, 0.0, "call") == pytest.approx(0.6, abs=1e-5)

def test_below_intrinsic_returns_nan():                   # Review Focus 3
    assert np.isnan(implied_vol(4.0, 105, 100, 0.5, 0.0, 0.0, "call"))

def test_above_upper_bound_returns_nan():                 # Review Focus 3
    assert np.isnan(implied_vol(101.0, 100, 100, 0.5, 0.0, 0.0, "call"))

def test_expiry_returns_nan():                            # Review Focus 1
    assert np.isnan(implied_vol(5.0, 105, 100, 0.0, 0.0, 0.0, "call"))
```

- [ ] **Step 4: Run them to verify they fail.** Run `pytest product/tests/vol -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 5: Implement `implied_vol`.** Check the no-arbitrage bounds first, then run Newton from a Brenner-Subrahmanyam initial guess. Switch to bisection on `[1e-6, 5.0]` whenever a Newton step leaves the bracket or vega falls below `1e-8`.
- [ ] **Step 6: Run the tests to verify they pass.** Run `pytest product/tests/vol -v`. Expected: all PASS.
- [ ] **Step 7: Checkpoint** in lesson 02. Then **engagement stage E0 fires** (discovery; the assistant runs it in character, outside this plan).
- [ ] **Step 8: Commit** (when asked): `feat(options-vol): P2 implied volatility solver`.

---

### Task 4: Collector skeleton (pulled forward after P1)

> Do this task **right after Task 2**, before Task 3, so real history starts accumulating early
> (spec section 7). It is numbered 4 only to keep the maths tasks together.

**Files:**
- Create: `product/src/volplatform/data/__init__.py`, `schema.py`, `collector.py`
- Create: `product/scripts/collect_snapshot.py`
- Test: `product/tests/data/test_collector.py`, `product/tests/data/test_collector_live.py` (marked `network`)

**Interfaces:**
- Produces:
  - `SNAPSHOT_COLUMNS: tuple[str, ...]` in `schema.py` = `("snapshot_ts", "underlying", "spot", "expiry", "strike", "option_type", "bid", "ask", "last", "volume", "open_interest", "yf_implied_vol", "last_trade_ts", "flags")`.
  - `FetchFn = Callable[[str], tuple[float, pd.DataFrame]]`, returning (spot, raw chain).
  - `collect(underlying: str, fetch: FetchFn, now: datetime) -> pd.DataFrame`, which normalises to `SNAPSHOT_COLUMNS` and sets `flags` (`"zero_bid"`, `"crossed"`, `"stale"`, `"missing_iv"`, comma-joined, empty if clean).
  - `save_snapshot(df: pd.DataFrame, root: Path) -> Path`, writing `root/underlying=<U>/date=<YYYY-MM-DD>/snapshot_<HHMMSS>.parquet` through a temporary file followed by an atomic rename.
  - `yfinance_fetch(underlying: str) -> tuple[float, pd.DataFrame]` (the real network fetch).
  - CLI: `python product/scripts/collect_snapshot.py --underlyings ^SPX SPY`. Exit code 0 when everything succeeded, 1 if any underlying failed.

- [ ] **Step 1: Mini-lesson** (a section at the end of lesson 01): what an option chain is, bid/ask/mid, open interest, and why we keep raw quotes and flag them instead of cleaning them on the way in.
- [ ] **Step 2: Write failing tests** with a fake `fetch` (no network):

```python
def test_normalises_to_schema(): ...          # columns == SNAPSHOT_COLUMNS; one row per raw quote
def test_flags_bad_quotes_without_dropping(): # Review Focus 5
    ...  # a raw row with bid=0 and one with bid>ask stay in the output, flagged "zero_bid" and "crossed"
def test_empty_chain_raises():                # Review Focus 5
    with pytest.raises(ValueError, match="empty chain"): collect("^SPX", fake_empty, now)
def test_schema_change_raises():              # Review Focus 5: a raw frame missing "strike"
    with pytest.raises(KeyError): collect("^SPX", fake_missing_strike, now)
def test_save_is_atomic(tmp_path, monkeypatch):  # Review Focus 5
    ...  # make the parquet write raise; assert no file is left under tmp_path
def test_cli_exits_nonzero_when_a_fetch_fails(): ...  # inject a raising fetch; exit code 1, the other underlying still saved
```

- [ ] **Step 3: Run them to verify they fail.** Run `pytest product/tests/data -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 4: Implement** `schema.py`, `collector.py` and the CLI. The data root comes from `VOLPLATFORM_DATA_DIR`, defaulting to `D:\options-vol-data`. Log with the standard `logging` module to `<root>/collector.log`.
- [ ] **Step 5: Run the tests to verify they pass.** Run `pytest product/tests/data -v`. Expected: all PASS.
- [ ] **Step 6: Live check.** Run `pytest product/tests/data -m network -v`, then run the CLI once by hand. Expected: parquet files exist for `^SPX` and `SPY` under the data root.
- [ ] **Step 7: Schedule it.** Register a daily Windows task at 21:30 IST, after the US open (the time is Krishna's choice). Document the command in `README.md`:

```bash
schtasks /Create /SC DAILY /ST 21:30 /TN "options-vol-collector" /TR "\"<repo>\options-vol-platform\product\.venv\Scripts\python.exe\" \"<repo>\options-vol-platform\product\scripts\collect_snapshot.py\" --underlyings ^SPX SPY"
```

- [ ] **Step 8: Commit** (when asked): `feat(options-vol): option-chain snapshot collector skeleton`.

---

### Task 5: P3 Monte Carlo

**Files:**
- Create: `lessons/03-monte-carlo.md`
- Create: `product/src/volplatform/montecarlo/__init__.py`, `gbm.py`
- Create: `product/experiments/p3_convergence.py`
- Test: `product/tests/montecarlo/test_gbm.py`

**Interfaces:**
- Consumes: `bs_price` from Task 2.
- Produces:
  - `@dataclass(frozen=True) class MCResult: price: float; std_error: float; n_paths: int`.
  - `simulate_gbm_terminal(S, T, r, q, sigma, n_paths: int, rng: np.random.Generator, antithetic: bool = False) -> np.ndarray`.
  - `mc_price_european(S, K, T, r, q, sigma, option_type: str, n_paths: int, rng: np.random.Generator, method: Literal["plain", "antithetic", "control"] = "plain") -> MCResult`.

- [ ] **Step 1: Lesson.** Lesson 03 covers: the law of large numbers and the CLT; standard error falling as `1/sqrt(N)`; exact GBM simulation of the terminal price; antithetic variates; control variates, using the discounted terminal price as the control because its mean `S·e^{-qT}` is known, and deriving the optimal coefficient `beta`.
- [ ] **Step 2: Ready check.** Krishna explains why 4x the paths only halves the error, and why a control variate needs a known mean.
- [ ] **Step 3: Write failing tests:**

```python
@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_within_three_standard_errors_of_closed_form(method):   # spec threshold
    # grid: K in {80, 100, 120}, T in {0.25, 1.0}, both types; n_paths=200_000; rng=np.random.default_rng(7)
    ...  # abs(res.price - bs_price(...)) < 3 * res.std_error

def test_variance_reduction_actually_reduces():
    # same rng seed and n_paths: se(control) < se(antithetic) < se(plain) for an ATM call
    ...

def test_reproducible_with_seed(): ...   # same seed gives an identical MCResult
```

- [ ] **Step 4: Run them to verify they fail.** Run `pytest product/tests/montecarlo -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 5: Implement** `gbm.py`. For antithetic, `std_error` is computed on the pair averages, not the raw draws. For control, estimate `beta` from the same sample.
- [ ] **Step 6: Run the tests to verify they pass.** Expected: all PASS.
- [ ] **Step 7: Convergence experiment.** `p3_convergence.py` prints a table of N in {1e3, 1e4, 1e5, 1e6} × method → error and standard error, and saves a log-log plot to `product/experiments/out/p3_convergence.png`. Krishna writes the interpretation into lesson 03. The slope should be about -0.5.
- [ ] **Step 8: Checkpoint** in lesson 03. **Commit** (when asked): `feat(options-vol): P3 Monte Carlo with variance reduction`.

---

### Task 6: P4 Heston (Fourier pricing and QE simulation)

**Files:**
- Create: `lessons/04-heston.md`
- Create: `product/src/volplatform/models/__init__.py`, `heston.py`, `heston_qe.py`
- Test: `product/tests/models/test_heston.py`, `product/tests/models/test_heston_qe.py`

**Interfaces:**
- Consumes: `bs_price` (Task 2), `implied_vol` (Task 3), `MCResult` (Task 5).
- Produces:
  - `@dataclass(frozen=True) class HestonParams: v0: float; kappa: float; theta: float; xi: float; rho: float`, with method `feller_ok() -> bool` (`2*kappa*theta > xi**2`). Here `xi` is the vol-of-vol.
  - `heston_charfn(u: np.ndarray, T, r, q, params: HestonParams) -> np.ndarray` (characteristic function of `ln(S_T/S)`, in the "little Heston trap" form).
  - `heston_price(S, K, T, r, q, params: HestonParams, option_type: str) -> np.ndarray | float`. Gil-Pelaez/Lewis integration with `scipy.integrate.quad` per strike; puts via parity.
  - `simulate_heston_qe(S, T, r, q, params, n_steps: int, n_paths: int, rng) -> np.ndarray` (terminal prices).
  - `mc_heston_price(S, K, T, r, q, params, option_type, n_steps, n_paths, rng) -> MCResult`.

- [ ] **Step 1: Lesson.** Lesson 04 covers: why constant vol fails (the smile from lesson 02); the Heston SDEs and what each parameter does to the smile; mean reversion and the Feller condition; Itô's lemma at the level needed; characteristic functions and why Fourier inversion prices options; the "Heston trap" and the stable formulation; why naive Euler simulation goes negative and how Andersen's QE scheme fixes it.
- [ ] **Step 2: Ready check.** Krishna explains what `rho < 0` does to the smile and why, what the Feller condition protects, and why we need two independent pricing methods.
- [ ] **Step 3: Write failing tests** in `test_heston.py`:

```python
BASE = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)

def test_matches_quantlib_analytic_heston():
    # ql.HestonModel + ql.AnalyticHestonEngine; K in [70, 130], T in {0.25, 1.0, 2.0}
    ...  # abs diff < 1e-6

def test_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=0.0)
    assert heston_price(100, 100, 1.0, 0.05, 0.0, p, "call") == pytest.approx(
        bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call"), abs=1e-4)

def test_put_call_parity(): ...                  # same form as Task 2, tolerance 1e-8

def test_negative_rho_produces_downward_skew():
    ...  # implied_vol at K=80 > at K=100 > at K=120

@pytest.mark.parametrize("params", [               # Review Focus 4
    HestonParams(0.04, 0.5, 0.04, 1.5, -0.95),     # Feller violated, strong skew
    HestonParams(0.09, 5.0, 0.02, 0.9, 0.95),      # rho near +1
])
def test_harsh_parameters_stay_finite(params):
    ...  # T=5.0, K in [50, 150]: prices finite, within no-arbitrage bounds
```

  In `test_heston_qe.py`:

```python
@pytest.mark.slow
def test_qe_agrees_with_fourier_within_three_se():  # spec threshold
    # BASE, K in {80, 100, 120}, T=1.0, n_steps=100, n_paths=200_000, rng seed 11
    ...  # abs(mc.price - heston_price) < 3 * mc.std_error

def test_qe_variance_never_negative():             # Review Focus 4
    ...  # Feller-violating params, 50 steps, 20_000 paths: the internal variance path min >= 0

def test_qe_fast_smoke(): ...                      # 5_000 paths, ATM: within 5 SE (runs in CI)
```

- [ ] **Step 4: Run them to verify they fail.** Run `pytest product/tests/models -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 5: Implement `heston.py`.** Use the "little trap" form of the characteristic function (Albrecher et al. 2007) and integrate with `quad` on `[0, inf)` with `limit=200`.
- [ ] **Step 6: Implement `heston_qe.py`** using Andersen's QE scheme with switching threshold `psi_c = 1.5` and the martingale-corrected log-spot step. Expose the variance path through a private helper so the test can check non-negativity.
- [ ] **Step 7: Run the tests to verify they pass.** Run `pytest product/tests/models -v`, then `pytest product/tests/models -m slow -v`. Expected: all PASS.
- [ ] **Step 8: Smile experiment.** Plot Heston implied-vol smiles while varying one parameter at a time, and save the plots to `product/experiments/out/p4_smiles.png`. Krishna writes what each parameter does into lesson 04.
- [ ] **Step 9: Checkpoint** in lesson 04. Update `CLAUDE.md` current state to "Part 1 done". **Commit** (when asked): `feat(options-vol): P4 Heston Fourier pricer and QE simulation`.

---

## End of Part 1

- [ ] Full suite green: `pytest product -v` (CI set) and `pytest product -m "slow" -v` (local).
- [ ] Lessons 00–04 and 02b exist, each with a Checkpoint section.
- [ ] Collector has run daily since Task 4.
- [ ] The assistant writes the Part 2 plan (P5–P7, E1).
