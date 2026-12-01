# ADR-0002: Rust compute core behind a pure-Python reference

Status: accepted (2026-11-29)

## Context
Monte Carlo, Heston QE simulation, batch implied vol over whole chains, and (later) the
millions of synthetic surfaces for the neural surrogate are CPU-bound loops.

## Decision
- `product/rust/volcore` is a PyO3 extension (abi3, Python >= 3.11) built with maturin.
- Every Rust function has a NumPy reference in `volplatform`. `volplatform._accel` dispatches
  to Rust when it is installed; `VOLPLATFORM_NO_RUST=1` forces Python. Tests run both.
- Parallel random numbers: Xoshiro256++ with one jumped stream per fixed-size chunk, so a
  result depends on (seed, chunk size) and never on the number of threads.
- Rust and NumPy backends use different random streams: they agree statistically
  (within standard errors), not bit-for-bit.

## Consequences
The package installs and passes tests without a Rust toolchain. Any divergence between the
two backends is caught by the same tests.
