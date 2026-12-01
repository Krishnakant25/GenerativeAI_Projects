# ADR-0003: OCaml typed payoff DSL and static-arbitrage checker

Status: accepted (2026-11-29)

## Context
Desks describe structured payoffs (spreads, collars, capped calls) that must be priced
consistently under different models. Getting a hand-written decomposition wrong is a silent
pricing error.

## Decision
- `product/ocaml` (dune, OCaml 5.3) holds a small expression language over the terminal
  price `S`, with a two-type checker (Scalar, Payoff). `Payoff * Payoff` is a type error, so
  every accepted payoff is piecewise-linear and therefore replicates **exactly** as
  `cash + units·S + Σ wᵢ·call(Kᵢ)`. The compiler computes that replication.
- The same binary runs the static-arbitrage checks (bounds, monotone, slope, butterfly,
  calendar). A Python reference implementation exists and the tests require agreement.
- Interface: one executable, JSON on stdin and stdout. No FFI, so the OCaml side can't
  crash the Python process, and errors always come back as JSON.

## Consequences
Pricing an exotic payoff costs one subprocess call plus N vanilla prices under any model.
The OCaml toolchain is optional at runtime: tests marked `ocaml` skip if the binary is absent.
