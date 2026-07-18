# Open decisions — LLM Gateway (owner: Krishna)

Each has a default so work can start; override any of them. Once decided, each becomes an ADR in
`docs/decisions/`.

## D1 — Project name
Repo/product name. Needs to be memorable on a resume line and GitHub.
- Options to spark ideas: `relay`, `bulwark`, `steadyllm`, `gatekit`, or a plain descriptive
  `llm-gateway-slo`.
- **Default until decided:** `llm-gateway-slo`.

## D2 — Trace store at deploy time
- **(a) SQLite (WAL) even in deployment** — zero infra, one file to back up; ceiling ~dozens of RPS. *(default)*
- (b) Neon/Supabase free Postgres from Phase 5 — survives redeploys natively, adds network dependency.
- Either way the migration path is an ADR.

## D3 — Streaming support timing
- **(a) SSE streaming in Phase 1** — harder up front; honest OpenAI-compat. *(default)*
- (b) Defer to Phase 5 — faster early phases, but "compat" claim is weaker and retrofit is painful.

## D4 — PII stack
- **(a) Regex pack + Presidio (spaCy) hybrid** — better recall on names; heavier dependency. *(default)*
- (b) Regex-only v1, NER later — leaner, weaker eval story.

## D5 — Hedged retries (duplicate request to a second provider when primary is slow)
- (a) In scope Phase 2 — strong distributed-systems signal, but burns free-tier quota.
- **(b) Ship behind a config flag, off by default, benchmark it once for the docs.** *(default)*

## D6 — Deployment target (needs to be always-on for uptime history)
- **Resolved: (a)** — see [ADR-0003](docs/decisions/0003-deployment-target.md).
- **(a) Oracle Cloud Always-Free VM** — genuinely always-on, real Linux ops story (systemd, disk,
  logs); most setup effort. *(default)*
- (b) Your own PC + Cloudflare Tunnel — $0, full control, but uptime tied to your PC being on;
  weakens the SLO story.
- (c) Railway/Render free — easiest, but sleep/limits distort uptime numbers.

## D7 — Status page build
- **(a) Self-rendered (FastAPI + htmx/Jinja or small React page)** — full control, no extra infra. *(default)*
- (b) Grafana Cloud free tier — impressive dashboards fast, but less "I built it" signal.

## D8 — Local fallback model
- **(a) `llama3.2:3b` via Ollama** — safe fit in 6GB VRAM alongside the embedder. *(default)*
- (b) `qwen2.5:3b` — often better quality; verify VRAM headroom.

## D9 — License & positioning
- **(a) MIT + "self-host it" README** — maximizes stars/users signal. *(default)*
- (b) Source-available, portfolio-only.

## D10 — Post-v1.0 roadmap order (Phases 7–8)
- **(a) Structured-output enforcement (`v1.1`) first, then drift canaries + replay lab (`v1.2`)**
  — enforcement is a user-facing feature with a citable benchmark; canaries/replay gain value the
  longer they run, but need traffic history first. *(default)*
- (b) Canaries + replay first — start the drift-detection clock earlier; enforcement later.
- (c) Cut one of them entirely — a smaller, fully-operated surface beats a bigger, thinner one;
  legitimate call if time gets tight.

## D11 — Structured-output enforcement default posture
- **(a) Opt-in per key** — conservative; enforcement latency is visible in the benchmark before
  anyone pays it. *(default)*
- (b) On by default for requests declaring `response_format` — stronger product claim, bolder.
