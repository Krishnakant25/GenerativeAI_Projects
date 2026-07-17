# LLM Gateway with SLOs — Product Architecture

> **One-liner:** A self-hostable reliability layer that sits between any application and LLM providers
> (Groq / Gemini / OpenRouter / local Ollama), guaranteeing uptime, latency, and cost budgets that
> the providers themselves do not.

**Positioning:** small-scale rebuild of the LiteLLM / Portkey product category, engineered and
*operated* like production — SLOs, incident history, and cost dashboards are the product.

---

## 1. Product surface

### What a user (developer) gets
- **One OpenAI-compatible endpoint** (`POST /v1/chat/completions`) — point any existing SDK at the
  gateway by changing `base_url`. Zero client code changes. This is non-negotiable: OpenAI-compat is
  why LiteLLM won its category.
- **A gateway API key** with per-key budgets (requests/day, tokens/day, $/month) and rate limits.
- **A public status page** — uptime, p50/p95/p99 latency per provider, error rates, cost-per-request,
  cache hit rate, and the incident log. This page IS the portfolio artifact.
- **Admin dashboard** — key management, budget config, live traffic, provider health.

### Stated SLOs (published on the status page)
| SLO | Target | Measured as |
|---|---|---|
| Availability | 99.5% monthly | successful responses / total valid requests |
| Latency | p95 < 3.5s (non-streaming, ≤1k output tokens) | gateway-measured end-to-end |
| Budget enforcement | 100% | no key ever exceeds its configured budget |
| Failover time | < 2s | provider failure → fallback response begins |

SLOs are deliberately achievable-but-not-trivial on free tiers. Missing one → blameless postmortem
in `docs/postmortems/`. That's a feature, not a failure.

---

## 2. System architecture

```
                                ┌──────────────────────────────────────────────┐
                                │                 GATEWAY (FastAPI, async)      │
                                │                                              │
 client ──/v1/chat/completions──▶  ① Auth & key resolution                     │
                                │  ② Budget + rate-limit check (fail fast)     │
                                │  ③ PII redaction (pre-egress)                │
                                │  ④ Semantic cache lookup ──── hit ──▶ return │
                                │  ⑤ Provider selection + fallback chain       │
                                │        │ circuit breakers per provider       │
                                │        ▼                                     │
                                │   ┌─────────┐ ┌────────┐ ┌────────────┐      │
                                │   │ Groq    │ │ Gemini │ │ OpenRouter │ ...  │
                                │   └─────────┘ └────────┘ └────────────┘      │
                                │        │            fallback of last resort  │
                                │        ▼            ┌────────────────┐       │
                                │  ⑥ Response normalize ◀──│ Ollama (local) │  │
                                │  ⑦ Cost metering + trace write               │
                                └──────────────┬───────────────────────────────┘
                                               │ async, out of request path
                              ┌────────────────┴─────────────────┐
                              │  Trace store (SQLite → Postgres)  │
                              │  Metrics (Prometheus format)      │
                              │  Status page + admin dashboard    │
                              │  Alerting (Telegram bot)          │
                              └───────────────────────────────────┘
```

### Request path components

**① Auth & key resolution** — gateway-issued API keys (hashed at rest), each mapped to a config:
allowed models, budgets, cache policy, redaction policy.

**② Budget & rate-limit enforcement** — token-bucket rate limiting + running spend counters.
Checked *before* any provider call so an exhausted key costs nothing. Budget state must survive
restarts (persisted, not in-memory only).

**③ PII redaction (pre-egress)** — detect and mask PII (emails, phones, Aadhaar/PAN patterns,
names) *before* the prompt leaves for an external API. Local-only processing. Reversible masking
(`<PII_EMAIL_1>` placeholders restored in the response) as a configurable per-key policy.
This is the security story interviewers will probe.

**④ Semantic cache** — embed the normalized prompt (local `sentence-transformers`, runs on the
RTX 2060 or CPU), nearest-neighbor lookup over recent entries; serve cached response above a
similarity threshold. Exact-match cache (hash) checked first — it's free. Per-key opt-out, TTLs,
and a **false-hit eval suite** (see §4) because a wrong cache hit is worse than a slow answer.

**⑤ Provider selection + fallback chain** — ordered chain per model class, e.g.
`groq/llama-3.3-70b → openrouter/free-tier → gemini-2.5-flash → ollama/llama3.2 (local, last resort)`.
Per-provider **circuit breakers** (open after N failures in window, half-open probe to recover) and
**hedged retries** (optional: fire backup request if primary exceeds latency budget).
Rate-limit awareness: track each provider's remaining quota from response headers; skip providers
that are throttled rather than burning a request to find out.

**⑥ Response normalization** — all providers mapped back to OpenAI response schema, including
usage (tokens) accounting and streaming (SSE pass-through).

**⑦ Metering & tracing** — every request writes one structured trace: key, model requested, provider
used, fallback depth, cache status, tokens in/out, computed cost (per-provider price table,
$0 for local), latency breakdown (queue/redact/cache/provider), outcome. Written async so
observability never adds user-facing latency.

### Control plane
- **Status page** — public, reads aggregated metrics; shows SLO compliance, per-provider health,
  incident history. Must be up even when the data plane is degraded (static-generated or separate
  process).
- **Admin dashboard** — key CRUD, budget edits, config as versioned YAML (config changes are
  git-tracked deploys, not DB mutations — this is a deliberate, defensible decision).
- **Alerting** — Telegram bot: SLO burn-rate alerts, circuit-breaker opens, budget threshold (80%)
  warnings.

---

## 3. Technology choices (defaults — final call is yours, see DECISIONS.md)

| Concern | Default choice | Why |
|---|---|---|
| Language/framework | Python 3.12 + FastAPI + httpx (async) | your stack; async is mandatory for a proxy |
| Provider SDKs | raw `httpx` calls, thin adapters | fewer deps, full control of retries/headers; SDKs hide what you need to demonstrate |
| Cache embeddings | `sentence-transformers` all-MiniLM-L6-v2, local | 384-dim, ~5ms on 2060, $0 |
| Vector lookup | FAISS flat index in-process (rebuildable from trace store) | scale is small; no infra to babysit |
| Trace store | SQLite (WAL mode) → Postgres (Neon free) when deployed | start simple, document the migration as an ADR |
| Metrics | Prometheus client lib → self-rendered status page | Grafana Cloud free tier optional later |
| PII detection | regex pack + Presidio (spaCy NER) hybrid | regex for Indian ID patterns, NER for names |
| Local fallback model | Ollama `llama3.2:3b` (fits 6GB VRAM) | always-available last resort |
| Load testing | Locust | published load-test report is a launch artifact |
| Packaging | Docker + docker-compose; `pip install`-able | "self-hostable" claim must be real |
| CI | GitHub Actions: lint, unit, integration (mock providers), eval suite | visible discipline |

**Free-tier provider pool:** Groq (fast Llama), Google Gemini 2.5 Flash (your existing Vertex/AI
Studio experience), OpenRouter free models, Mistral free tier, local Ollama. All keyed in `.env`,
never in code.

---

## 4. Testing & evaluation strategy (the hirability core)

1. **Unit tests** — budget math, cost tables, circuit-breaker state machine, PII regexes.
   Property-based tests (Hypothesis) on budget accounting: no interleaving of requests may
   overspend a budget.
2. **Integration tests** — mock provider harness that simulates: 429s, 500s, timeouts, malformed
   JSON, slow-drip streaming, silent model swaps. Fallback behavior asserted per scenario.
3. **Chaos suite** — a `chaos/` script that kills providers (blocks their DNS / injects failures via
   the mock layer) while Locust drives traffic; assert SLO compliance during failure. Recorded runs
   become status-page incident entries.
4. **Semantic-cache eval** — a labeled dataset of prompt pairs (`should-hit` / `must-not-hit`);
   published precision/recall of the cache at the chosen threshold. Target: publishable claim like
   *"38% token savings at <1% false-hit rate."*
5. **PII eval** — labeled prompt set with planted PII; published detection recall per PII type.
   No "100%" claims — publish the misses and their analysis.
6. **Load test report** — Locust: max RPS at SLO-compliant latency on the deployment target,
   before/after semantic cache. Published as `docs/loadtest.md`.

CI gates: unit + integration on every PR; eval suites on any change touching cache, redaction, or
routing config; regression in a published metric blocks merge.

---

## 5. Operations plan (this is what makes it "one step from production")

- **Deployment**: Docker on an always-on free host (see DECISIONS.md D6). Dogfood it: route your
  own other projects' LLM calls through the gateway so there is *real* traffic and real incidents.
- **Runbook** (`docs/runbook.md`): what to do when — provider dies, budget DB corrupts, cache
  poisons, disk fills.
- **Postmortems** (`docs/postmortems/YYYY-MM-DD-title.md`): blameless, template-driven. Seed
  candidates: a provider deprecation (you have Gemini 2.0→2.5 scar tissue — recreate and document
  it), a free-tier rate-limit storm, a cache false-hit found by the eval suite.
- **Weekly ops note** (`docs/ops-log.md`): uptime, spend ($0 target with math), notable traffic.
- **Versioned releases** with changelogs: `v0.1 core proxy` → `v0.2 fallbacks+breakers` →
  `v0.3 semantic cache` → `v0.4 budgets+PII` → `v0.5 status page` → `v1.0 SLO-backed`.

## 6. Explicit non-goals (scope control — write these in the README)

- No fine-tuning, no RAG, no agent features — this is pure infrastructure.
- No multi-node horizontal scaling (single-node + SQLite/Postgres; document the scale ceiling and
  what you'd change — that paragraph is itself an interview artifact).
- No billing/payments — budgets meter cost, they don't charge anyone.
- No UI polish beyond a clean status page — the dashboards can be functional, the *numbers* are
  the product.

## 7. Relationship to the router project

The gateway is the **chassis**; the router (`../llm-router`) is a pluggable **routing strategy**
inside step ⑤. Build the gateway with a `RoutingStrategy` interface from day one
(`static_chain` first; the router project later ships a `classifier_router` implementation).
Two repos, one story: *"I built the reliability layer, then the intelligence layer on top of it."*
