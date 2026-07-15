# Postmortem: Ollama cold-start blows the p95 latency SLO

- **Date:** 2026-07-15
- **Duration:** first request after an idle period (~20–25s), single-request
- **Impact:** the first request routed to the local Ollama fallback after the model was evicted
  from memory took ~23s end-to-end, versus the 3.5s p95 target. With low traffic volume this one
  sample dominated the window's p95 and flipped the status page to **degraded**.
- **Severity:** SEV3

Blameless. We describe systems and decisions, not people.

## Summary

While validating the Phase 5 status page, the first `chat-fast` request after an idle period fell
through to the local Ollama provider (Groq unconfigured in this environment) and took ~23s — Ollama
had to load `llama3.2:3b` into memory from cold. That single slow sample pushed the window p95 to
~23s and the status page correctly graded the latency SLO as missed. Subsequent requests were sub-
second.

## Timeline (local time)

- `T0` — first request after idle; routed groq (unconfigured) → ollama.
- `T0+~23s` — response returned; Ollama had cold-loaded the model.
- `T0+23s` — `/status` recomputed the window and showed p95 ≈ 23s → **degraded**.
- `T0+30s` — subsequent requests returned in <1s; the breach was a single cold sample.

## Root cause

The latency SLO (p95 < 3.5s) is measured end-to-end and includes provider model load time. A local
Ollama model evicted from RAM must be reloaded on the next call — a one-time ~20s cost that is real
user-facing latency, not a measurement artifact. At low traffic, one such sample is above the 95th
percentile of a small window, so it fully determines the reported p95.

## What went well / what went poorly

- **Well:** the SLO grading is honest — it did not hide a genuine 23s response. The trace recorded
  the real latency and the status page reflected it without special-casing.
- **Poorly:** we have no separation between "cold start" and "steady state" latency, and no warm-up,
  so a fallback to a cold local model looks like an outage in the numbers.

## Action items

| Action | Owner | Status |
|---|---|---|
| Keep the local model warm (periodic keep-alive ping to Ollama) in the deploy | Krishna | todo |
| Report p95 excluding the first-N cold requests, or tag cold-start traces, so steady-state latency is visible separately | Krishna | todo |
| Publish cold-start vs warm latency as a known characteristic in the load-test report (Phase 6) | Krishna | todo |
