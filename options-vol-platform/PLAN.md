# Plan

Roadmap: `docs/superpowers/plans/2026-10-24-roadmap.md`. Part 1 detail:
`docs/superpowers/plans/2026-10-24-part1-quant-core.md`.

| Phase | Status |
|-------|--------|
| P0 scaffold, CI, ADRs | done |
| P1 Black-Scholes + Greeks | done (QuantLib < 1e-8) |
| Collector skeleton | done; first live snapshot 2026-11-29; daily schedule pending approval |
| P2 implied vol | done (Python + Rust) |
| P3 Monte Carlo | done (Python + Rust; 3-SE checks and z-score calibration) |
| P4 Heston | done (Fourier vs QuantLib < 1e-6; QE in Python + Rust within 3 SE) |
| OCaml payoff DSL + arbitrage checker | done |
| P5 data pipeline (hardened) | done: DuckDB store, chain builder, robust parity forwards, synthetic snapshots |
| P6 calibration | done: COS search + quad report; RMSE 0.017 vol pt on synthetic; instability study |
| P7 SVI/SSVI + cleaning | done: SVI slices, arbitrage-free SSVI, Durrleman + calendar checks, outlier cleaning |
| Real-data findings | see CLAUDE.md |
| P8 neural surrogate | done: mean 0.0069 vol pt (pass), max 0.73 (fail), 79-89x vs P6 (fail); ADR-0005 |
| P9 deep hedging | done: lowest CVaR95 at all costs, 2-9% better; ADR-0006 |
| P10 risk engine | done: book Greeks, scenario grid, historical VaR/ES, P&L attribution (sticky strike) |
| P11 service + UI | done: 18 audited operations, jobs, model registry, API keys, offline UI, Docker (CI-verified); ADR-0007 |
| P12 risk copilot (MCP) | done: 76% dev / 83% held-out correct, 100% numeric faithfulness after guards; 2 of 5 targets missed; ADR-0008 |
| P13 SFT+DPO | dropped 2026-11-29 (resume already shows SFT/DPO); copilot uses stock local model |
| P14 simulation-based inference | optional, not started |
| Engagement E0-E5 | next: run live |
