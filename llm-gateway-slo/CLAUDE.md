# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

**Phases 0–5 complete** (`v0.1` proxy → `v0.5` observability). Design docs remain the source of
truth for intent:
- `ARCHITECTURE.md` — the product/system architecture (source of truth for design).
- `PLAN.md` — six-phase build plan (Phase 0 → v1.0), each phase ends in a shippable release + published artifact.
- `DECISIONS.md` — nine decisions (D1–D9), each with a chosen default.

Built so far: OpenAI-compatible endpoint, provider adapters (Groq/OpenRouter/Gemini/Ollama),
`RoutingStrategy` + `StaticChain`, circuit breakers + retries + timeout budgets + rate-limit
skipping, async SQLite tracing, mock-provider harness, chaos suite, semantic cache (exact + MiniLM
+ eval-tuned threshold + antonym/swap guard), persistent per-key **budgets** (Hypothesis property
test), token-bucket **rate limits**, **PII redaction** (reversible, eval'd), **alerts**
(logging/Telegram), and **observability** (`/metrics` Prometheus, self-rendered `/status`,
`/admin/overview`, SLO grading, incident history from postmortems). Post-P5 retrofits (Jul 2026):
**priority admission + load shedding** (`admission.py`; per-key `priority` class, batch sheds
first with 429 + `Retry-After`, outcome `shed` excluded from availability but published),
**`/v1/embeddings`** (served by the shared cache embedder at $0; reports the embedder actually
used), **cache invalidation groups** (entries tagged with the inserting key; `POST
/admin/cache/purge`), and **spend anomaly alerts** (`spendwatch.py`; today vs. trailing-7-day
baseline, dedup per key per UTC day, started in lifespan only). **Next up: Phase 6 (deploy,
dogfood, operate — the public URL, load test, and real ops history).** When a decision in
`DECISIONS.md` gets made, record it as an ADR in `docs/decisions/`. Do not silently deviate from a
chosen default — surface it.

**Observability reads, never blocks the write path:** `Analytics` opens its own read connection to
the trace DB (WAL); the request path only ever enqueues traces. `/metrics` and `/status` call
`traces.flush()` first so they reflect just-written traffic. Availability = success / (success +
`provider_error`); `client_error` traces (budget/rate/PII/bad-request) are excluded — set the right
`kind` in `_finish_error` when adding new rejection paths.

**Request path order in `service.complete()`** (matches ARCHITECTURE.md): rate-limit → budget
admit → PII redact → cache lookup → **admission (priority slot; may shed)** → provider fallback
chain → restore PII in response → settle budget → trace. Admission gates provider dispatch only —
cache hits and policy rejections never consume a slot, and the slot is released in a `finally`.
`complete()` takes either a full `KeyPolicy` (enforces budget/rate/PII/cache/priority) or the
lightweight `key_name`/`cache_enabled` args (tests, no policy enforcement, priority "standard").
Outcome kinds in `_finish_error`: `provider_error` (counts against SLO), `client_error`
(caller's fault), `shed` (gateway backpressure) — the latter two are excluded from availability.

**Eval-tuned constants are load-bearing:** the cache `similarity_threshold` (0.90) and the guard
in `gateway/cache/guards.py` come from `docs/cache-eval.md`. If you change the embedder, dataset,
or guard, re-run `python eval/run_cache_eval.py` and update the threshold to the reported
operating point — don't hand-edit it.

## What this project is

A self-hostable **LLM gateway** — a reliability layer between applications and LLM providers (Groq / Gemini / OpenRouter / Mistral / local Ollama). It's a small-scale, production-*operated* rebuild of the LiteLLM/Portkey category. **The product is the operational evidence** — published SLOs, incident postmortems, and cost dashboards — not just the proxy code. This is a portfolio project; the git history, phase releases, and honest published metrics are deliberate deliverables.

Companion repo: `../llm-router` is a pluggable routing strategy that plugs into the gateway's provider-selection step. Keep routing *intelligence* out of this repo — the gateway only exposes a `RoutingStrategy` interface (`static_chain` first).

## Stack & commands

Python 3.11+ (dev machine is 3.11), FastAPI + async `httpx` (raw calls, thin per-provider
adapters — no vendor SDKs). `src/` layout; tests import `gateway.*` (from `src`) and `tests.*`
(project root) via `pyproject.toml`'s `pythonpath`.

```bash
pip install -e ".[dev]"                      # install with dev deps
ruff check .                                 # lint (also: ruff format .)
pytest                                        # full suite (no API keys needed — mock harness)
pytest tests/test_breaker.py -q               # a single test file
pytest tests/test_chaos.py::test_recovery_returns_traffic_to_primary   # a single test
uvicorn gateway.main:app --reload --app-dir src   # run the gateway locally
python chaos/run_chaos.py                     # regenerate the chaos report table
python eval/run_cache_eval.py                 # re-tune cache threshold → docs/cache-eval.md
python eval/run_pii_eval.py                   # PII recall/over-redaction → docs/pii-eval.md
```

The semantic cache needs the `embeddings` extra for the real MiniLM model
(`pip install -e ".[dev,embeddings]"`); tests and offline runs use `cache.embedder: hashing`
(deterministic, no torch). The test suite never downloads a model.

Not yet wired: Docker/compose, Hypothesis property tests, Locust load tests (Phases 4/6).
**Note:** the git repo root is the parent `Git_Projects` monorepo, so this project's
`.github/workflows/ci.yml` only triggers if surfaced at the repo root — verify CI wiring before
relying on it.

## Architecture — the request path (ARCHITECTURE.md §2)

A request to `POST /v1/chat/completions` (OpenAI-compatible) flows through, in order:
1. **Auth & key resolution** — gateway-issued keys hashed at rest, each mapped to config (allowed models, budgets, cache/redaction policy).
2. **Budget + rate-limit check** — token-bucket + running spend counters, checked *before* any provider call so an exhausted key costs nothing. **Budget state must persist across restarts.**
3. **PII redaction (pre-egress)** — mask PII locally *before* the prompt leaves for an external API; reversible `<PII_EMAIL_1>` placeholders restored in the response.
4. **Semantic cache** — exact-match (hash) first, then MiniLM embeddings + in-process FAISS nearest-neighbor. A wrong cache hit is worse than a slow answer, so this is gated by a false-hit eval suite.
5. **Provider selection + fallback chain** — ordered chain per model class, per-provider circuit breakers (closed/open/half-open), optional hedged retries. Ollama (local) is the last-resort fallback.
6. **Response normalization** — all providers mapped back to the OpenAI response schema, including token usage and SSE streaming pass-through.
7. **Metering & tracing** — every request writes one structured trace (async, off the request path) to SQLite (WAL) → Postgres when deployed.

Control plane (out of request path): public **status page** (must stay up when the data plane is degraded), **admin dashboard** (config as git-tracked versioned YAML, not DB mutations), and **Telegram alerting**.

## Non-obvious constraints (do not violate these)

- **OpenAI compatibility is non-negotiable** — clients point their existing SDK at the gateway by changing only `base_url`. Zero client code changes.
- **Async everywhere** — this is a proxy; observability/tracing must never add user-facing latency (writes are async).
- **The mock-provider harness (Phase 1) is the backbone of all later testing** — it simulates 429s, 500s, timeouts, malformed JSON, slow streaming. Chaos and integration suites build on it.
- **Config changes are deploys, not runtime DB edits** — provider chains and per-key config live in versioned YAML that's git-tracked.
- **Published metrics are honest** — eval reports publish the *misses* and their analysis; no "100%" claims. A missed SLO becomes a blameless postmortem in `docs/postmortems/`, which is a feature.
- **CI gates regressions in published metrics** — changes touching cache, redaction, or routing must pass the relevant eval suite; a regression blocks merge.

## Explicit non-goals (ARCHITECTURE.md §6)

No fine-tuning, no RAG, no agent features (pure infrastructure). No multi-node horizontal scaling (single-node + SQLite/Postgres). No billing/payments (budgets meter cost, they don't charge). No UI polish beyond a clean status page.
