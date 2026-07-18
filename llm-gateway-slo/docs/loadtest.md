# Load test — local baseline (Phase 6, in progress)

**Status: this is a dev-laptop baseline, not the published Phase 6 number.** The Phase 6 exit
criterion calls for a load test against the *deployed* Oracle Ampere VM with real provider keys.
That run has not happened yet. What follows is the harness working end-to-end plus what a
local run can and cannot tell us — published here rather than held back, because the parts it
cannot measure are as informative as the parts it can.

- Harness: [`loadtest/locustfile.py`](../loadtest/locustfile.py)
- Run: `locust -f loadtest/locustfile.py --host http://127.0.0.1:8101 --headless -u 20 -r 5 -t 3m`
- Date: 2026-07-18 · 20 concurrent users, 3 minutes, 1854 requests
- Host: Windows dev laptop. Gateway via uvicorn (single worker). **No cloud provider keys set**,
  so every cache miss fell through the chain to local CPU-only Ollama (`llama3.2:3b`).

## Why the numbers are reported separately

The gateway fronts backends whose latencies differ by three orders of magnitude. A blended p95
would mostly report the traffic mix, so cached and provider-backed paths are measured through
separate keys and reported as separate numbers. Isolation is by **key**, not by prompt wording —
see the section below for why that distinction turned out to matter.

## Cached path — gateway overhead

This is the number the gateway is actually responsible for: auth, budget check, rate limit, PII
redaction, cache lookup, trace enqueue. No provider call.

| Metric | Value |
|---|---|
| Requests | 1677 |
| Failures | 0 (0.00%) |
| Median | 55 ms |
| p95 | 170 ms |
| p99 | 240 ms |
| Max | 373 ms |
| Throughput | 9.4 RPS (of 10.4 RPS aggregate) |
| Gateway-measured cache p95 | 151 ms (`gateway_provider_latency_p95_ms{provider="cache"}`) |

Comfortably inside the 3500 ms p95 SLO. Note this p95 is **contended** — an earlier run without
provider traffic in the mix showed cache-hit p95 of 110 ms and 33 RPS. The provider path's
collapse (below) taxed the cached path too, which is itself worth knowing: on a single uvicorn
worker, slow provider calls are not fully isolated from fast cached ones.

Cache effectiveness across the run: **99.8% hit ratio, 294,560 tokens saved** (first run).

## Provider path — not measurable on this host

| Metric | Value |
|---|---|
| Requests | 177 |
| Failures | **174 (98.3%)** — HTTP 502 |
| Successful provider calls | 4 |
| Ollama p95 (the 4 that completed) | 47,922 ms |
| Median response time | **9 ms** |

That 9 ms median is not a fast provider — it is the **circuit breaker fast-failing**. CPU-only
Ollama on a laptop cannot serve concurrent requests; calls exceeded the 60 s timeout budget, the
breaker opened (6 times during the run, ending `half_open`), and subsequent requests were refused
in single-digit milliseconds instead of hanging. Chain exhausted → 502.

**The gateway behaved correctly here.** Timeout budget enforced, breaker opened under sustained
failure, fast-fail instead of pile-up, and the failures landed in `provider_error` (counted
against availability) rather than being quietly hidden. Measured availability for the window was
**0.905**, correctly graded as missing the 0.995 SLO.

What this run therefore does *not* establish: hosted-provider latency, RPS at SLO-compliant
latency on the miss path, or before/after-cache throughput. Those need the deploy plus at least
one hosted provider key. **This is the single largest gap remaining in Phase 6.**

Notably `gateway_shed_total` was **0** — admission-based shedding never engaged, because the
breaker fast-failed requests before concurrency reached the `max_concurrent: 8` threshold. The
shedding path is exercised by the chaos suite but remains unproven under real load; a deployed
run with a *working* slow provider is what would exercise it.

## A load test that measured the wrong thing

The first version of the harness generated miss traffic as `"Give me fact number {uuid4} about
networking."`, assuming a unique string guarantees a cache miss. The run reported a healthy-looking
**provider-miss p95 of 150 ms**.

It was wrong. `/metrics` showed `provider_served_total{provider="cache"} = 2985` against
`{provider="ollama"} = 20` — **93% of the supposed provider traffic was served from cache**. A
UUID contributes almost nothing to a MiniLM sentence embedding, so every variant scored above the
0.90 similarity threshold and matched its siblings. The "provider" number was a cache number
wearing a disguise.

Fixed by isolating the miss path through a `cache: false` key rather than by prompt wording.
Textual uniqueness does not defeat a *semantic* cache, and no amount of prompt-shuffling would
have fixed it.

**This has a consequence beyond the load test.** Prompts that differ only by an embedded
identifier — `"summarize order 8891"` vs `"order 8892"`, `"status of ticket 412"`, `"fact number
N"` — are a real production traffic pattern, and on the current threshold they will share a
cached answer. That is a false hit of exactly the kind [`cache-eval.md`](cache-eval.md) exists to
prevent, and the guard in `cache/guards.py` does not cover it: it handles polarity flips and
argument swaps, not identifier collisions. The eval set (100 pairs) has only ~5 pairs of this
shape, which is why the operating point looks clean.

**Fixed 2026-07-18.** 16 pairs of this shape were added to `eval/data/cache_pairs.jsonl` (12
must-not-hit with differing IDs, 4 should-hit with *matching* IDs so the eval catches the guard
over-firing), and `guards.py` gained an identifier-mismatch rule: it rejects a candidate hit when
both prompts carry identifiers and the sets differ. Measured on the new 116-pair set:

| | Before | After |
|---|---|---|
| False-hit rate at 0.90, guard on | 0.0% | **0.0%** |
| False-hit rate at 0.90, guard **off** | 10.0% (5) | **24.2% (15)** |
| Recall | 58.0% | **59.3%** |
| Chosen threshold | 0.90 | **0.90** (unchanged) |

The guard-off column is the real finding: this failure class was almost a quarter of the
must-not-hit set and nothing was catching it. Recall did not regress — it rose slightly, because
the matching-identifier pairs are served correctly. Threshold unchanged, so no config edit.

## Follow-ups

1. **Re-run this test on the deployed VM with a hosted provider key** — the only way to get the
   miss-path and before/after-cache numbers Phase 6 actually calls for.
2. **Exercise the shedding path under load** once a provider is slow-but-working rather than
   failing outright.
3. **Consider multiple uvicorn workers** — a single worker let slow provider calls tax cached
   requests; worth measuring before blaming the gateway's own overhead.
