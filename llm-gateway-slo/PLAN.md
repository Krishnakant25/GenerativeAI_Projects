# LLM Gateway with SLOs — Plan of Action

Six core phases to `v1.0`, then a differentiator roadmap (`v1.1`, `v1.2`). Each phase ends in a
**shippable release with a published artifact** (the hirability receipt). Suggested pace: 1–1.5
weeks per phase alongside work. Every phase lists an exit criterion — do not start the next phase
until it's met; half-finished phases read as boasting, finished ones read as engineering.

Work in feature branches with real PR descriptions; CI green before merge; tag each phase's
release (`v0.1` … `v1.2`). The git history is itself an artifact.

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
- **`RoutingStrategy` interface defined now**, with `StaticChainRouter` (YAML chains) as the only
  implementation — the router project plugs in here later with zero gateway changes. Write
  **ADR-002: the RoutingStrategy interface** (contract, why dispatch policy is pluggable but
  reliability is not).
- `/v1/embeddings` endpoint served by local MiniLM (the model loads in Phase 3 for the cache;
  stub the endpoint now, wire it then if preferred).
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
- **Priority queue + load shedding:** per-key priority classes (`interactive`/`standard`/`batch`);
  queue-depth thresholds; batch sheds first with `429 + Retry-After`. Thresholds documented.
- Chaos suite v1: scripted provider-kill and overload scenarios against the mock harness,
  asserting fallback *and* shedding behavior.

**Exit:** kill any single provider under Locust load → error rate stays ~0, failover < 2s; drive
overload → batch sheds before interactive queues; chaos suite green in CI.
**Artifact:** `v0.2` + `docs/chaos-report-01.md` (scenario table: failure injected → observed
behavior → latency impact). This is your first "operational scars" document.

## Phase 3 — Semantic cache (`v0.3`)
- Exact-match cache (prompt hash) → semantic cache (MiniLM embeddings + FAISS), TTL, per-key
  policy, invalidation groups (per-key namespace purge).
- Build the cache eval dataset (~200 pairs: should-hit / must-not-hit — generate candidates with a
  free API, label by hand). Eval runs in CI; threshold tuned against it.
- Cache metrics in traces: hit type, similarity score, tokens saved.
- Wire `/v1/embeddings` for real (model is now resident).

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
  Reserve a panel slot for the router's Routing Report (it renders here once installed).
- **Spend forecasting + anomaly alerts:** per-key day-over-day cost forecast; Telegram alert on
  divergence (catches runaway-loop clients — a real, common incident class).
- Admin dashboard (minimal): keys, budgets, live traffic tail.

**Exit:** status page live at a public URL, updating from real traffic; one simulated
spend-anomaly alert demonstrated.
**Artifact:** `v0.5` + the URL itself.

## Phase 6 — Deploy, dogfood, operate (`v1.0`)
- Dockerize; deploy to Oracle Cloud Always-Free VM (D6 resolved, ADR-0003); secrets via env.
- **Dogfood:** route your other projects' LLM calls through the gateway — this creates real
  traffic, real incidents, real numbers, and (later) the router's training/shadow traffic.
  Optionally invite 3–5 friends' projects (real users).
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

## Differentiator roadmap (post-v1.0 — pick order via DECISIONS.md D10/D11)

## Phase 7 — Structured-output enforcement (`v1.1`)
- `response_format` JSON-schema support: validate → local-model repair → grammar-constrained
  re-generation (llama.cpp) → typed error. Per-key config flag.
- **Conformance benchmark:** raw per-provider schema-violation rates vs. through-gateway, with
  enforcement latency cost.

**Exit:** benchmark published; enforcement on by default for opted-in keys.
**Artifact:** `v1.1` + `docs/conformance-benchmark.md` — a genuinely rare, citable number.

## Phase 8 — Drift canaries + traffic replay lab (`v1.2`)
- **Drift canaries:** scheduled canary prompts with expected-behavior checks per provider; alert +
  status-page entry + dated evidence bundle on deviation. Run continuously from day of ship.
- **Replay lab:** anonymize + replay captured traces against a candidate provider/model/config;
  emit a migration report (judge-scored quality delta, cost delta, latency delta, worst regressions).
- Demonstrate with one real migration decision (e.g., swap a chain's mid-tier provider) driven by
  a replay report.

**Exit:** canaries running in production; one migration report published and acted on.
**Artifact:** `v1.2` + `docs/migration-report-01.md`; if a canary catches a real silent provider
change, write it up immediately — that post travels.

---

## Risks & honest mitigations
- **Free-tier host limits** → D6 resolved to Oracle Always-Free (truly always-on); measure and
  publish any VM constraints as part of the ops story rather than hiding them.
- **Provider free tiers change/vanish** → that's not a risk, that's postmortem + replay-lab
  material. The architecture (adapters + chains) exists precisely to absorb it.
- **Scope creep toward routing intelligence** → lives behind `RoutingStrategy` in the router
  project; the gateway core ships only static chains.
- **Roadmap features ballooning pre-v1.0** → Phases 7–8 are explicitly post-v1.0; a live, operated
  v1.0 beats a feature-rich v0.6 in every hiring conversation.
- **Motivation decay** → phase releases are individually shippable; even stopping after Phase 3
  leaves a coherent, demo-able product.
