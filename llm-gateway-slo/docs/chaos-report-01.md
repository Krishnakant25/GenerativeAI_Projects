# Chaos report 01 — reliability layer (v0.2)

**What this is:** the first "operational scars" document. It records how the gateway behaves
when providers fail, using the scripted provider-kill harness from `tests/test_chaos.py` and
the report generator `chaos/run_chaos.py`. These scenarios run in CI, so the behavior below is
regression-guarded, not a one-off demo.

**Reproduce:** `python chaos/run_chaos.py` (200 concurrent requests per scenario).

## Setup

- Chain under test: `primary → secondary → local` (the `chat-default` shape).
- Retry policy: `max_attempts=2`, jittered backoff (zeroed here for determinism).
- Circuit breaker: opens after **3** failures in a 30s window, **5s** cooldown, then a
  half-open probe.
- Providers are the in-process mock harness, so **absolute latencies are not meaningful here**
  and are deliberately omitted — real latency/failover timing is measured against a deployed
  target in the Phase 6 Locust load test (`docs/loadtest.md`). This report is about *behavior*.

## Results

| Scenario | Success | Provider distribution | Observed behavior |
|---|---|---|---|
| baseline (all healthy) | 200/200 | primary=200 | breaker closed; primary serves all |
| primary down (5xx) | 200/200 | secondary=200 | retries exhaust, fail over; primary breaker **opens** |
| primary rate-limited (429) | 200/200 | secondary=200 | primary **throttled** (breaker open via Retry-After), traffic to secondary |
| primary timeouts | 200/200 | secondary=200 | timeout budget trips, fail over; primary breaker opens |
| primary + secondary down (5xx) | 200/200 | local=200 | falls through to **local last-resort** ($0) |
| primary recovers after cooldown | 200/200 | primary=200 | breaker **open → closed** via half-open probe; traffic returns |
| total outage (all 5xx) | 0/200 | ERROR=200 | **fails fast with 502**, no hang |

## What this demonstrates

- **Error rate stays at zero while any provider in the chain is healthy.** Single- and
  double-provider kills are invisible to the client; the request is served by the next
  provider down the chain, and the local model is a genuine $0 last resort.
- **The circuit breaker does its job twice over.** After the failure threshold it stops
  sending doomed requests to a dead provider (fail fast, not fail slow), and once the provider
  recovers, a single half-open probe closes it and traffic returns automatically.
- **Rate limits are respected proactively.** A 429 with `Retry-After` throttles the provider
  for the stated window rather than burning quota to rediscover the limit each request.
- **Total outage fails cleanly.** When every provider is down the gateway returns 502 fast
  rather than hanging — the client gets a definite answer it can act on.

## Honest limitations (to close in later phases)

- Latency/failover *timing* under real network conditions is unmeasured here — that is the
  Phase 6 load test's job. The `< 2s failover` SLO is not yet substantiated with numbers.
- Retries add calls to a failing provider before the breaker opens; the tuning of
  `max_attempts` vs. failover latency is a knob we will benchmark, not assert, in Phase 6.
- Hedged retries (a backup request to a second provider when the primary is slow) are out of
  scope for v0.2 — deferred behind a config flag per DECISIONS.md D5.
