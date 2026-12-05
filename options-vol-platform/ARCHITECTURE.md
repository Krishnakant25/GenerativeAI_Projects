# Architecture

```
options-vol-platform/
  product/                    standalone, installable; never mentions the client
    src/volplatform/          Python: reference implementations + orchestration
      pricing/                Black-Scholes price, closed-form and finite-difference Greeks
      vol/                    implied vol (bounds check, safeguarded Newton + bisection)
      montecarlo/             GBM Monte Carlo: plain, antithetic, control variate
      models/                 Heston: charfn, quad Fourier price, COS price, QE simulation
      surface/                SVI/SSVI fits, quote cleaning, static-arbitrage checks
      data/                   collector, DuckDB store, chain builder (parity forwards), synthetic chains
      calibration.py          Heston calibration (COS search, quad report, multi-start)
      surrogate/              P8: IV-surface MLP ensemble, data generation, LM calibration, OOD
      hedging/                P9: Heston paths, hedging losses, delta and deep hedgers
      risk/                   P10: book, Greeks, scenario grid, historical VaR/ES, attribution
      service/                P11: operation table, audit log, model registry, jobs, API, UI
      copilot/                P12: MCP server, Ollama agent, provenance guards, eval set + scoring
      contracts.py            price any piecewise-linear payoff via the OCaml DSL
      _accel.py               optional dispatch to the Rust core
    rust/volcore/             Rust (PyO3): batch BS + IV, parallel MC, Heston QE, COS IV surfaces
    ocaml/                    OCaml: typed payoff DSL -> exact replication; arbitrage checker
    tests/                    pytest; QuantLib and cross-backend references
  engagement/                 (later) client deployment; imports product, never the reverse
```

## Three languages, one rule
Python is the reference for every numerical method. Rust re-implements the hot loops and is
tested against Python (ADR-0002). OCaml owns the parts where a type system catches errors
that tests alone would not: what payoffs are replicable, and arbitrage checks (ADR-0003).

```
UI / scheduler / copilot ──► HTTP API ──► Platform.execute (validate, run, audit)
                                                      │
Python caller ──► volplatform ──► _accel ──► volcore (Rust, in-process, GIL released)
                       │
                       └──► contracts ──► volpayoff (OCaml, subprocess, JSON stdin/stdout)
```

## Product / engagement boundary
`engagement/` depends on `product/` via `pip install -e ../product`. `product/` never imports
or names the engagement or the client. Client needs reach the product only through extension
points (adapters, config); a field-to-product memo records what should become a feature.

## Data
Market data lives outside the repo at `VOLPLATFORM_DATA_DIR` (default `D:\options-vol-data`):
`underlying=<U>/date=<YYYY-MM-DD>/snapshot_<HHMMSS>.parquet`. Raw quotes are flagged
(`zero_bid`, `crossed`, `stale`, `missing_iv`), never dropped.
