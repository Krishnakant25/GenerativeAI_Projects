# llm-router

Route every LLM request to the **cheapest model that can actually answer it** — trivial
prompts to a local Llama, hard ones to a frontier model — and prove it with a published
benchmark.

> Small-scale rebuild of the model-routing category (Martian / NotDiamond / OpenRouter's
> auto-router). The differentiator is the evidence: a published routing-accuracy report and
> a real shadow-deploy → evaluate → promote/rollback loop.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the design, [`PLAN.md`](PLAN.md) for the phased
build (R0 → v1.0), and [`DECISIONS.md`](DECISIONS.md) for open decisions.

## Status

**Phase R0 (scaffold & interfaces) — done.** There is no classifier yet; that is R2/R3.
What exists today:

- The **tier ladder** (`llm_router.tiers`) — `trivial → standard → complex → reasoning`,
  cheapest first, with the one-rung `escalate()` primitive that D8's low-confidence rule
  will use.
- **`StaticRouter`** (`llm_router.static`) — pins every request to one tier. It implements
  the gateway's `RoutingStrategy`, proving the plugin seam end to end, and it is the
  **control** the classifier must beat: `StaticRouter("reasoning")` *is* the
  all-big-model baseline the cost savings in R2 get measured against.
- [**ADR-0001**](docs/decisions/0001-classifier-not-llm-routes.md) — why a discriminative
  classifier, not an LLM, makes the routing decision.

**Next up: R1 (difficulty dataset + judge calibration)** — the long pole, and the
prerequisite for every later phase.

## How it plugs into the gateway

The router ships as a routing strategy for [`../llm-gateway-slo`](../llm-gateway-slo).
**The router decides *which tier*; the gateway guarantees *the tier answers*** (auth,
budgets, fallback chains, retries, tracing). One line switches a gateway over:

```python
from llm_router.static import StaticRouter

service = ChatService(config, providers, StaticRouter(tier="standard"), traces)
```

A tier names a **gateway model class**, never a provider or model — the gateway's versioned
YAML owns what actually serves it. So swapping the model behind a tier (expect this whenever
free-tier providers change) is a gateway config deploy, not a router code change.

To serve the ladder, the gateway's config must declare one model class per tier:

```yaml
models:
  tier-trivial:    { chain: [{ provider: ollama, model: llama3.2:3b }] }
  tier-standard:   { chain: [{ provider: groq,   model: llama-3.3-70b-versatile }] }
  tier-complex:    { chain: [{ provider: gemini, model: gemini-2.5-flash }] }
  tier-reasoning:  { chain: [{ provider: gemini, model: gemini-2.5-pro }] }
```

If a tier's class is missing, the router returns **no route** (the gateway 404s) rather than
quietly serving from a tier nobody chose — a silent misroute is the exact failure this
project exists to measure.

Every plan carries a `reason` and `policy_version` that the gateway writes to the request
trace; the benchmark and shadow reports are built by reading those columns back.

## Development

```bash
pip install -e ".[dev]"          # the router
pip install -e ../llm-gateway-slo # the gateway: unpublished local sibling, needed for the seam
pytest                            # full suite
pytest tests/test_tiers.py -q     # a single file
pytest tests/test_gateway_seam.py::test_routing_reason_reaches_the_trace  # a single test
ruff check .                      # lint (also: ruff format .)
```

Without the gateway installed, `pytest` still runs — the seam tests skip (`-rs` shows why)
and the gateway-free suite (the tier ladder, and later the feature extractors and policy
engine) runs standalone.

CI lives at the monorepo root (`.github/workflows/llm-router-tests.yml`), path-scoped to
this project and to the gateway's routing contract.
