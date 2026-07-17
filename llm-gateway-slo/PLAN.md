# LLM Gateway with SLOs — Plan of Action

Six phases, each ending in a **shippable release with a published artifact** (the hirability
receipt). Suggested pace: 1–1.5 weeks per phase alongside work. Every phase lists an exit
criterion — do not start the next phase until it's met; half-finished phases read as boasting,
finished ones read as engineering.

Work in feature branches with real PR descriptions; CI green before merge; tag each phase's
release (`v0.1` … `v1.0`). The git history is itself an artifact.

---

## Phase 0 — Repo & discipline scaffold (1–2 days)
- Init repo, `pyproject.toml`, ruff + pytest, GitHub Actions (lint + tests on PR).
- `README.md` skeleton: problem statement, SLO table (aspirational, marked "not yet measured"),
  architecture diagram from ARCHITECTURE.md.
- `docs/decisions/` (ADR template), `docs/postmortems/` (template), `.env.example`.
- Write **ADR-001: why build a gateway instead of using LiteLLM** (answer: to own and demonstrate
  the reliability engineering; state honestly what LiteLLM does better).

**Exit:** CI badge green on an empty-but-structured repo.

## Phase 1 — Core proxy (`v0.1`)
- OpenAI-compatible `POST /v1/chat/completions` (non-streaming first, then SSE streaming).
- Provider adapters: Groq + Gemini + Ollama (raw httpx, normalize responses + token usage).
- Static model→provider mapping in YAML config; `RoutingStrategy` interface stubbed now
  (the router project plugs in here later).
- Structured trace written per request (SQLite, async writer).
- Integration test harness with a **mock provider** (configurable failures/latency) — this harness
  is the backbone of all later phases.

**Exit:** point the openai Python SDK at the gateway and get correct responses from all three
providers; traces visible in SQLite; CI runs integration tests against the mock provider.
**Artifact:** `v0.1` release + a short "how the mock-provider harness works" note.

## Phase 2 — Reliability layer (`v0.2`)
- Fallback chains from config; per-provider circuit breakers (closed/open/half-open, tested as a
  state machine); retry policy with jittered backoff; per-provider timeout budgets.
- Provider rate-limit tracking from response headers; throttled providers skipped proactively.
- Chaos suite v1: scripted provider-kill scenarios against the mock harness, asserting behavior.

**Exit:** kill any single provider under Locust load → error rate stays ~0, failover < 2s, chaos
suite green in CI.
**Artifact:** `v0.2` + `docs/chaos-report-01.md` (scenario table: failure injected → observed
behavior → latency impact). This is your first "operational scars" document.

## Phase 3 — Semantic cache (`v0.3`)
- Exact-match cache (prompt hash) → semantic cache (MiniLM embeddings + FAISS), TTL, per-key policy.
- Build the cache eval dataset (~200 pairs: should-hit / must-not-hit — generate candidates with a
  free API, label by hand). Eval runs in CI; threshold tuned against it.
- Cache metrics in traces: hit type, similarity score, tokens saved.

**Exit:** eval-backed threshold chosen; false-hit rate < 1% on the eval set.
**Artifact:** `v0.3` + `docs/cache-eval.md` — precision/recall curve, chosen operating point,
and **the failure cases with analysis**. The honest failure table is the hirability signal.

## Phase 4 — Budgets, keys, PII (`v0.4`)
- Gateway API keys (hashed), per-key config; token-bucket rate limits; persistent spend counters
  with per-provider price tables ($0 local).
- Property-based tests (Hypothesis): no concurrent interleaving can overspend a budget.
- PII redaction: regex pack (email/phone/Aadhaar/PAN) + Presidio NER for names; reversible
  placeholder masking; per-key policy; PII eval set with published per-type recall.
- Telegram alerts: budget 80%, breaker opens.

**Exit:** budget property tests pass; PII eval published with misses documented.
**Artifact:** `v0.4` + `docs/pii-eval.md` + ADR on the redact-vs-block policy choice.

## Phase 5 — Observability & status page (`v0.5`)
- Prometheus-format `/metrics`; SLO computation (availability, p95, burn rate).
- Public status page: SLO compliance, per-provider health/latency, cost-per-request, cache hit
  rate, incident history (rendered from postmortem files — incidents are part of the product).
- Admin dashboard (minimal): keys, budgets, live traffic tail.

**Exit:** status page live at a public URL, updating from real traffic.
**Artifact:** `v0.5` + the URL itself.

## Phase 6 — Deploy, dogfood, operate (`v1.0` and beyond)
- Dockerize; deploy to the always-on target (DECISIONS.md D6); secrets via env.
- **Dogfood:** route your other projects' LLM calls through the gateway — this creates real
  traffic, real incidents, real numbers. Optionally invite 3–5 friends' projects (real users).
- Locust load-test on the deployed target → `docs/loadtest.md` (RPS at SLO-compliant latency,
  before/after cache).
- Run for 4+ weeks: weekly ops log; write ≥2 real postmortems (candidates: rate-limit storm,
  provider behavior change, disk/DB issue — something WILL happen, that's the point).
- README final pass: kill superlatives; lead with measured numbers and the status page link.

**Exit / definition of done for "hirable":**
- 30+ days of published uptime history,
- ≥2 genuine postmortems,
- load-test + cache-eval + PII-eval reports published,
- one cost writeup ("N requests/month served at $0 — here's the math"),
- LinkedIn/blog post walking through one incident end-to-end.

---

## Risks & honest mitigations
- **Free-tier host sleeps/coldstarts** → pick an always-on target (D6) or measure and publish
  cold-start impact as part of the SLO story rather than hiding it.
- **Provider free tiers change/vanish** → that's not a risk, that's postmortem material. The
  architecture (adapters + chains) exists precisely to absorb it.
- **Scope creep toward router features** → routing intelligence lives in `../llm-router`;
  the gateway only exposes the `RoutingStrategy` interface.
- **Motivation decay** → phase releases are designed to be individually shippable; even stopping
  after Phase 3 leaves a coherent, demo-able product.
