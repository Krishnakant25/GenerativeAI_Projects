# Options Vol Platform

European option pricing, volatility surfaces and risk, with a Rust compute core, an OCaml
contract language, and (in progress) an AI track: neural surrogate calibration, deep
hedging and a risk copilot.

Every number is checked against an independent reference: QuantLib, a closed form, a
second numerical method, or the other language's implementation.

## Quick start (Windows, from `product/`)
```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/maturin develop --release -m rust/volcore/Cargo.toml   # optional: Rust speed-ups
ocaml/build.sh                                                       # optional: payoff DSL
.venv/Scripts/python -m pytest -q
```

```python
from volplatform.pricing import bs_price, bs_greeks
from volplatform.models import HestonParams, heston_price
from volplatform.contracts import price_payoff_heston

bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call")            # 10.4506
p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
price_payoff_heston("call(95) - 2*call(100) + call(105)", 100, 0.5, 0.03, 0.0, p)
```

See `ARCHITECTURE.md`, `DECISIONS.md` and `PLAN.md`.

## Service
API, background jobs, audit log, model registry and a web UI: see `docs/service.md`.
`docker compose up -d --build` from `product/` runs it on http://127.0.0.1:8000.

## Data collector
Daily snapshots of ^SPX and SPY chains go to `VOLPLATFORM_DATA_DIR` (default
`D:\options-vol-data`). To schedule it daily at 21:30 IST:
```bash
schtasks /Create /SC DAILY /ST 21:30 /TN "options-vol-collector" /TR "\"<repo>\options-vol-platform\product\.venv\Scripts\python.exe\" \"<repo>\options-vol-platform\product\scripts\collect_snapshot.py\" --underlyings ^SPX SPY"
```
