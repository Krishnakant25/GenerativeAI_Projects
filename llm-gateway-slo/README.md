# llm-gateway-slo

A self-hostable **reliability layer** between your application and LLM providers
(Groq / Gemini / OpenRouter / local Ollama). One OpenAI-compatible endpoint, with
fallbacks, budgets, a semantic cache, PII redaction, and **published SLOs** —
guarantees the providers themselves don't give you.

> Small-scale rebuild of the LiteLLM / Portkey category, engineered and *operated*
> like production. The SLOs, incident postmortems, and cost dashboards are the product.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design, [`PLAN.md`](PLAN.md) for the
phased build, and [`DECISIONS.md`](DECISIONS.md) for open decisions.

## Status

**Phase 5 (observability & status page) — done.** Working today:

- OpenAI-compatible `POST /v1/chat/completions` (non-streaming).
- Provider adapters (Groq, Gemini, Ollama) over raw `httpx`, normalized to the OpenAI schema.
- Static fallback chain via a pluggable `RoutingStrategy` interface.
- **Per-provider circuit breakers** (closed/open/half-open), **retries with jittered backoff**,
  per-provider timeout budgets, and **proactive rate-limit skipping** (honours `Retry-After`).
- **Semantic cache** — exact-match (hash) then MiniLM-embedding nearest-neighbor, with an
  eval-chosen threshold and a lexical **guard** against the antonym / argument-swap false-hit
  class. Eval: [`docs/cache-eval.md`](docs/cache-eval.md) — **58% recall at 0% false-hit**.
- **Budgets & keys** — persistent per-key spend counters (requests/tokens per day, $/month) that
  survive restarts, enforced before any provider call; a **Hypothesis property test** proves no
  concurrent interleaving can overspend. Token-bucket rate limits. 80% / breaker-open alerts
  (logging by default, Telegram when configured).
- **PII redaction** — local, pre-egress, reversible masking (email/phone/Aadhaar/PAN/card);
  per-key `redact`/`block` policy. Eval: [`docs/pii-eval.md`](docs/pii-eval.md) — **86% recall**
  with misses and over-redaction published (no 100% claims).
- **Observability** — `GET /metrics` (Prometheus text format), a self-rendered public **`GET
  /status`** page (SLO compliance graded against targets, per-provider health, cache hit rate,
  cost, and incident history rendered from postmortems), and a minimal **`GET /admin/overview`**
  (per-key budget snapshots + live traffic tail). Availability counts server failures only;
  policy rejections don't count against the SLO.
- **Chaos suite** — scripted provider-kill scenarios asserting SLO-shaped behavior in CI
  (`tests/test_chaos.py`) → [`docs/chaos-report-01.md`](docs/chaos-report-01.md).
- Per-request structured traces written async to SQLite.
- Mock-provider test harness (configurable failures/latency) driving integration tests.

Incidents are part of the product: see the first real postmortem,
[`docs/postmortems/2026-07-15-ollama-cold-start-latency.md`](docs/postmortems/2026-07-15-ollama-cold-start-latency.md),
found while validating the status page. The public URL itself lands in Phase 6 (deploy).

The real embedder (`all-MiniLM-L6-v2`) needs the `embeddings` extra
(`pip install -e ".[dev,embeddings]"`); without it, set `cache.embedder: hashing` in
`config/gateway.yaml` to run fully offline (tests do this).

## SLOs (aspirational — not yet measured)

| SLO | Target |
|---|---|
| Availability | 99.5% monthly |
| Latency | p95 < 3.5s (non-streaming, ≤1k output tokens) |
| Budget enforcement | 100% |
| Failover time | < 2s |

These are targets, not measurements. Real numbers land in Phase 5 (status page) with a public URL.

## Quickstart

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows; use .venv/bin/activate on Linux/macOS
pip install -e ".[dev]"
cp .env.example .env                               # fill in provider keys (all optional)
uvicorn gateway.main:app --reload --app-dir src
```

Point any OpenAI SDK at it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-key-local")
resp = client.chat.completions.create(
    model="chat-default",
    messages=[{"role": "user", "content": "Hello"}],
)
print(resp.choices[0].message.content)
```

`model` is a gateway **model class** (see `config/gateway.yaml`), not a provider model — the
gateway resolves it to a provider fallback chain.

## Development

```bash
ruff check .        # lint
ruff format .       # format
pytest              # tests (integration tests run against the in-process mock provider — no keys needed)
pytest tests/test_chat_completions.py::test_fallback_on_provider_error   # single test
```

## Non-goals

No fine-tuning, no RAG, no agent features (pure infrastructure). No multi-node scaling
(single node + SQLite/Postgres). No billing. Routing *intelligence* lives in a companion repo
(`../llm-router`) behind the `RoutingStrategy` interface.

## License

MIT.
