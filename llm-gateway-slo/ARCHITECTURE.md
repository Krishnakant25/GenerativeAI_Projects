# LLM Gateway with SLOs — Product Architecture

> **One-liner:** A self-hostable reliability layer that sits between any application and LLM providers
> (Groq / Gemini / OpenRouter / local Ollama), guaranteeing uptime, latency, and cost budgets that
> the providers themselves do not.

**Positioning:** small-scale rebuild of the LiteLLM / Portkey product category, engineered and
*operated* like production — SLOs, incident history, and cost dashboards are the product.

**Composition model:** the gateway is a standalone, fully shippable product on its own. It also
exposes a `RoutingStrategy` interface through which the router project (`../llm-router`) plugs in
as a separately-versioned package — two repos, two resume entries, one operated deployment (see §8).

---

## 1. Product surface

### What a user (developer) gets
- **One OpenAI-compatible endpoint** (`POST /v1/chat/completions`) — point any existing SDK at the
  gateway by changing `base_url`. Zero client code changes. This is non-negotiable: OpenAI-compat is
  why LiteLLM won its category.
- **A local embeddings endpoint** (`POST /v1/embeddings`) — served by the gateway's own MiniLM model
  at $0. Nearly free to expose (the model is already loaded for the semantic cache) and makes the
  gateway useful to RAG apps immediately.
- **A gateway API key** with per-key budgets (requests/day, tokens/day, $/month), rate limits, and
  a priority class (see ②).
- **A public status page** — uptime, p50/p95/p99 latency per provider, error rates, cost-per-request,
  cache hit rate, provider-drift canary results, and the incident log. This page IS the portfolio
  artifact.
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
                                │  ② Budget/rate-limit check + priority queue  │
                                │  ③ PII redaction (pre-egress)                │
                                │  ④ Semantic cache lookup ──── hit ──▶ return │
                                │  ⑤ Provider selection + fallback chain       │
                                │        │ RoutingStrategy interface           │
                                │        │ circuit breakers per provider       │
                                │        ▼                                     │
                                │   ┌─────────┐ ┌────────┐ ┌────────────┐      │
                                │   │ Groq    │ │ Gemini │ │ OpenRouter │ ...  │
                                │   └─────────┘ └────────┘ └────────────┘      │
                                │        │            fallback of last resort  │
                                │        ▼            ┌────────────────┐       │
                                │  ⑥ Response normalize ◀──│ Ollama (local) │  │
                                │     + structured-output enforcement          │
                                │  ⑦ Cost metering + trace write               │
                                └──────────────┬───────────────────────────────┘
                                               │ async, out of request path
                              ┌────────────────┴─────────────────┐
                              │  Trace store (SQLite → Postgres)  │
                              │  Metrics (Prometheus format)      │
                              │  Status page + admin dashboard    │
                              │  Provider-drift canary scheduler  │
                              │  Traffic replay lab (offline)     │
                              │  Alerting (Telegram bot)          │
                              └───────────────────────────────────┘
```

### Request path components

**① Auth & key resolution** — gateway-issued API keys (hashed at rest), each mapped to a config:
allowed models, budgets, cache policy, redaction policy, priority class.

**② Budget & rate-limit enforcement + priority queueing** — token-bucket rate limiting + running
spend counters, checked *before* any provider call so an exhausted key costs nothing. Budget state
survives restarts (persisted, not in-memory only).
Under load, requests enter a **priority queue** (per-key priority class: `interactive` >
`standard` > `batch`); when queue depth crosses a threshold the gateway **sheds load** — batch
requests get `429 + Retry-After` before interactive requests ever queue. Backpressure behavior is
chaos-tested and its thresholds are published. This is textbook production engineering that almost
no portfolio project shows.

**③ PII redaction (pre-egress)** — detect and mask PII (emails, phones, Aadhaar/PAN patterns,
names) *before* the prompt leaves for an external API. Local-only processing. Reversible masking
(`<PII_EMAIL_1>` placeholders restored in the response) as a configurable per-key policy.
This is the security story interviewers will probe.

**④ Semantic cache** — embed the normalized prompt (local `sentence-transformers`, runs on the
RTX 2060 or CPU), nearest-neighbor lookup over recent entries; serve cached response above a
similarity threshold. Exact-match cache (hash) checked first — it's free. Per-key opt-out, TTLs,
**invalidation groups** (a key can purge its own namespace, e.g. after its knowledge base updates),
and a **false-hit eval suite** (see §4) because a wrong cache hit is worse than a slow answer.

**⑤ Provider selection + fallback chain** — dispatch goes through a **`RoutingStrategy`
interface**: `(request, features, config) → ordered provider chain`. The gateway ships
`StaticChainRouter` (human-authored, git-versioned YAML chains, e.g.
`groq/llama-3.3-70b → openrouter/free → gemini-2.5-flash → ollama/llama3.2 local last-resort`).
The router project later installs `ClassifierRouter` as a plugin — same interface, zero gateway
code changes; the ADR on this interface design is itself a portfolio artifact.
Per-provider **circuit breakers** (open after N failures in window, half-open probe to recover) and
**hedged retries** (optional: fire backup request if primary exceeds latency budget).
Rate-limit awareness: track each provider's remaining quota from response headers; skip throttled
providers rather than burning a request to find out.

**⑥ Response normalization + structured-output enforcement** — all providers mapped back to the
OpenAI response schema, including usage accounting and streaming (SSE pass-through).
When a request declares `response_format` (JSON schema), the gateway **guarantees conformance**:
validate → auto-repair (local model fixes malformed JSON) → constrained re-generation (llama.cpp
grammar on the local tier) → typed error as last resort. Per-provider conformance rates are
benchmarked and published ("provider X breaks schema 4% raw; through the gateway, <0.1% at +N ms
p95") — malformed output is the #1 cause of LLM-feature crashes in real products, and this feature
turns that fact into a headline metric.

**⑦ Metering & tracing** — every request writes one structured trace: key, model requested,
provider used, routing strategy + reason, fallback depth, cache status, tokens in/out, computed
cost (per-provider price table, $0 for local), latency breakdown (queue/redact/cache/provider),
outcome. Written async so observability never adds user-facing latency.

### Control plane

- **Status page** — public, reads aggregated metrics; shows SLO compliance, per-provider health,
  drift-canary results, incident history. Must be up even when the data plane is degraded
  (static-generated or separate process).
- **Provider-drift canary scheduler** — a fixed set of canary prompts with known-good expected
  behaviors runs against every provider on a schedule. When a provider silently changes model
  behavior (it happens, unannounced), the canaries catch it: alert + status-page entry + a dated
  evidence bundle. Catching one real silent provider change in the wild is a writeup that
  circulates — visibility that compounds into interviews.
- **Traffic replay lab (offline)** — replay anonymized captured traces against a new provider,
  model, or config *before* switching, producing a migration report: quality delta (judge-scored),
  cost delta, latency delta, and the specific requests that got worse. Turns every provider
  deprecation (your Gemini 2.0→2.5 scar) from an emergency into a documented, evidence-based
  migration decision.
- **Admin dashboard** — key CRUD, budget edits, config as versioned YAML (config changes are
  git-tracked deploys, not DB mutations — a deliberate, defensible decision).
- **Alerting (Telegram)** — SLO burn-rate alerts, circuit-breaker opens, budget threshold (80%)
  warnings, drift-canary failures, and **spend-anomaly alerts** (day-over-day cost forecast per
  key; alert when actuals diverge — "runaway agent loop" detection, a real and common incident).

---

## 3. Technology choices (defaults — final call is yours, see DECISIONS.md)

| Concern | Default choice | Why |
|---|---|---|
| Language/framework | Python 3.12 + FastAPI + httpx (async) | your stack; async is mandatory for a proxy |
| Provider SDKs | raw `httpx` calls, thin adapters | fewer deps, full control of retries/headers; SDKs hide what you need to demonstrate |
| Cache embeddings | `sentence-transformers` all-MiniLM-L6-v2, local | 384-dim, ~5ms on 2060, $0; also serves `/v1/embeddings` |
| Vector lookup | FAISS flat index in-process (rebuildable from trace store) | scale is small; no infra to babysit |
| Trace store | SQLite (WAL mode) → Postgres (Neon free) when deployed | start simple, document the migration as an ADR |
| Metrics | Prometheus client lib → self-rendered status page | Grafana Cloud free tier optional later |
| PII detection | regex pack + Presidio (spaCy NER) hybrid | regex for Indian ID patterns, NER for names |
| Structured-output repair | local Ollama model + llama.cpp grammar constraints | $0, deterministic conformance |
| Local fallback model | Ollama `llama3.2:3b` (fits 6GB VRAM) | always-available last resort |
| Load testing | Locust | published load-test report is a launch artifact |
| Packaging | Docker + docker-compose; `pip install`-able | "self-hostable" claim must be real |
| CI | GitHub Actions: lint, unit, integration (mock providers), eval suites | visible discipline |

**Free-tier provider pool:** Groq (fast Llama), Google Gemini 2.5 Flash (your existing Vertex/AI
Studio experience), OpenRouter free models, Mistral free tier, local Ollama. All keyed in `.env`,
never in code.

---

## 4. Testing & evaluation strategy (the hirability core)

1. **Unit tests** — budget math, cost tables, circuit-breaker state machine, priority-queue
   ordering, PII regexes. Property-based tests (Hypothesis) on budget accounting: no interleaving
   of requests may overspend a budget.
2. **Integration tests** — mock provider harness simulating: 429s, 500s, timeouts, malformed
   JSON, slow-drip streaming, silent model swaps. Fallback and shedding behavior asserted per
   scenario.
3. **Chaos suite** — a `chaos/` script that kills providers (blocks their DNS / injects failures
   via the mock layer) while Locust drives traffic; assert SLO compliance and correct load-shedding
   under failure. Recorded runs become status-page incident entries.
4. **Semantic-cache eval** — labeled prompt pairs (`should-hit` / `must-not-hit`); published
   precision/recall at the chosen threshold. Target claim: *"38% token savings at <1% false-hit
   rate."*
5. **PII eval** — labeled prompts with planted PII; published detection recall per PII type.
   No "100%" claims — publish the misses and their analysis.
6. **Structured-output conformance benchmark** — per-provider raw schema-violation rates vs.
   through-gateway rates, with the latency cost of enforcement.
7. **Load test report** — Locust: max RPS at SLO-compliant latency on the deployment target,
   before/after semantic cache. Published as `docs/loadtest.md`.

CI gates: unit + integration on every PR; eval suites on any change touching cache, redaction,
enforcement, or routing config; regression in a published metric blocks merge.

---

## 5. Operations plan (this is what makes it "one step from production")

- **Deployment**: Docker on the always-on host (D6 — resolved: Oracle Cloud Always-Free VM,
  ADR-0003). Dogfood it: route your own other projects' LLM calls through the gateway so there is
  *real* traffic and real incidents.
- **Runbook** (`docs/runbook.md`): what to do when — provider dies, budget DB corrupts, cache
  poisons, disk fills, queue backs up.
- **Postmortems** (`docs/postmortems/YYYY-MM-DD-title.md`): blameless, template-driven. Seed
  candidates: a provider deprecation (recreate the Gemini 2.0→2.5 experience through the replay
  lab), a free-tier rate-limit storm, a cache false-hit found by the eval suite, a drift-canary
  catch.
- **Weekly ops note** (`docs/ops-log.md`): uptime, spend ($0 target with math), notable traffic.
- **Versioned releases** with changelogs: `v0.1 core proxy` → `v0.2 reliability` →
  `v0.3 semantic cache` → `v0.4 budgets+PII` → `v0.5 status page` → `v1.0 SLO-backed` →
  `v1.1 structured outputs` → `v1.2 drift canaries + replay lab`.

## 6. Explicit non-goals (scope control — write these in the README)

- No fine-tuning, no RAG, no agent features — this is pure infrastructure.
- Routing *intelligence* lives in the router project, behind the `RoutingStrategy` interface —
  the gateway core ships only static, git-versioned chains.
- No multi-node horizontal scaling (single-node + SQLite/Postgres; document the scale ceiling and
  what you'd change — that paragraph is itself an interview artifact).
- No billing/payments — budgets meter cost, they don't charge anyone.
- No UI polish beyond a clean status page — the dashboards can be functional, the *numbers* are
  the product.

## 7. The resume line this project is built to produce
> "Built and operated a self-hosted LLM gateway with published SLOs — 99.5% availability over N
> days across free-tier providers, sub-2s chaos-tested failover, priority-based load shedding,
> semantic caching at X% token savings (<1% false-hit rate), guaranteed JSON-schema conformance,
> and 100% budget enforcement verified by property-based tests."

## 8. Relationship to the router project

The gateway is the **chassis**; the router (`../llm-router`) is a pluggable **routing strategy**
inside step ⑤ — a separately-versioned package with its own repo, README, benchmarks, and release
history, installed into the gateway like any dependency. One operated deployment serves both:
every dogfood request simultaneously feeds the gateway's SLO history and the router's routing
statistics, and the status page renders both stories at one URL.

On the resume they are two projects — each cites only its own attributable numbers (gateway:
uptime/failover/cache/enforcement; router: routing accuracy/cost savings/shadow cycles). The
interface between them is the third story: API design and separation of concerns, told in the ADR.
