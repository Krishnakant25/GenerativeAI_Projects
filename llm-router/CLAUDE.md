# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state — Phase R0 done

Scaffold, the tier ladder, `StaticRouter`, and ADR-0001 exist (20 tests, ruff clean). **There
is no classifier, no dataset, and no policy engine yet** — R2/R3 build those. `StaticRouter`
pins every request to one tier and ignores the prompt; that is the design, not a stub to fill in.

**Next up: R1 (difficulty dataset + judge calibration)** — the long pole. Judge calibration
(≥85% agreement with ~100 hand labels) comes *first*; everything downstream inherits its quality.

```bash
pip install -e ".[dev]"            # the router
pip install -e ../llm-gateway-slo  # the gateway — unpublished local sibling, needed for the seam
pytest                             # full suite (20 tests)
pytest tests/test_tiers.py -q      # a single file
ruff check .                       # lint
```

Without the gateway installed the seam tests skip rather than fail (`pytest -rs` shows why), so
the gateway-free suite still runs on a bare checkout. Keep it that way: `llm_router/__init__.py`
must not import `llm_router.static`, which pulls in the gateway.

CI is at the **monorepo root** (`.github/workflows/llm-router-tests.yml`), not in this directory
— GitHub Actions only reads workflows from the repo root. It is path-scoped to `llm-router/**`
*and* to the gateway's `routing.py` / `schemas.py`, because the seam tests are the only guard on
that shared contract.

The three design docs are the scope authority — read them over this file:
- `ARCHITECTURE.md` — product/system architecture; the five-stage router pipeline (§2).
- `PLAN.md` — phases R0–R5, each ending in a release + one published artifact.
- `DECISIONS.md` — nine open decisions (D1–D9), each with a chosen default.

D1–D9 are **defaults, not rulings**. They become ADRs once made. Don't silently deviate from a
default — surface it and let Krishna decide.

## What this project is

A router that classifies each request and dispatches it to the cheapest model that can answer it
(trivial → local Llama, standard → Groq, complex → Gemini Flash, reasoning → Gemini Pro), with
shadow routing to test candidates on live traffic before promoting them.

It ships as a `RoutingStrategy` plugin for the sibling `../llm-gateway-slo` repo (D2 default:
separate repo, installed as a plugin package), with a thin standalone FastAPI mode for demos.
**Division of labor:** the router decides *which tier*; the gateway guarantees *the tier answers*
(auth, budgets, fallback chains, tracing). Keep gateway concerns out of this repo.

This is a portfolio project. The deliverable is the **published evidence** — the routing-accuracy
benchmark, the judge-calibration note, the shadow-cycle writeup — not the routing code. Phase
artifacts are the product; git history and honest metrics are deliberate.

## The gateway seam (settled in R0 — this is a cross-repo contract)

`../llm-gateway-slo/src/gateway/routing.py` owns the contract. R0 widened it: `plan()` now takes
the whole `ChatCompletionRequest` (the router needs the prompt to classify) and returns a
`RoutingPlan(attempts, reason, policy_version)`.

```python
def plan(self, request: ChatCompletionRequest, config: GatewayConfig) -> RoutingPlan: ...
```

**Changing this signature means editing both repos in lockstep** — the gateway's `StaticChain`
and `service.py` call site, plus this repo's `StaticRouter`. The gateway's suite (99 tests) and
`tests/test_gateway_seam.py` here must both stay green.

Two properties of the seam that are load-bearing:

- **A tier names a gateway model class, never a provider/model.** `tier-trivial` etc. resolve
  through the gateway's versioned YAML. This keeps the gateway's "config changes are deploys"
  rule intact and makes a model swap (D4 expects these) a config deploy, not a router change.
  Don't hardcode providers in this repo.
- **`reason` and `policy_version` land in the trace row** (`routing_reason` / `policy_version`
  columns). The benchmark and shadow reports are built by reading those back, so a strategy that
  doesn't set them is unauditable. Adding a trace column requires a `_MIGRATIONS` entry in the
  gateway's `tracing.py` — `CREATE TABLE IF NOT EXISTS` never reaches a deployed DB, and
  `_drain` swallows write errors, so a missed migration means tracing silently *stops*.

**The request reaching `plan()` is already PII-redacted and cache-missed** — `service.complete()`
redacts at step ③ and checks the cache at ④ before routing at ⑤. So the router never sees raw
PII (good), but it also never sees cached traffic — cost-savings math must account for cache hits
separately or it will double-count them.

## Non-obvious constraints (do not violate these)

- **Never `git add .` from `D:\GenAI_udemy\Git_Projects`.** The git root is the parent multi-project
  monorepo with no root `.gitignore`. Doing this once already produced a commit containing only
  `.pyc` bytecode. Stage by explicit path, always.
- **Judge calibration comes first, not last.** The Gemini judge must hit ≥85% agreement with ~100
  hand labels (D5) *before* it labels the dataset — everything downstream inherits its quality. An
  uncalibrated judge is a rubber stamp.
- **Shadow output is never user-facing.** Mirroring is async and sampled (D7: 20%, capped by a daily
  shadow-token budget); user latency must be unaffected.
- **Misrouting is asymmetric.** Routing up costs cents; routing down costs a wrong answer. Hence
  low-confidence requests escalate a tier (D8). Confidence is load-bearing, not decoration.
- **Promotion criteria are pre-registered** in the policy YAML *before* a shadow cycle runs, so the
  decision can't be rationalized after seeing the numbers. Decisions are logged and reversible.
- **The policy engine stays pure** — `(class, confidence, capabilities, policy) → tier`,
  deterministic and exhaustively unit-testable. Policy is versioned YAML; a policy change is a
  deploy, not a runtime edit.
- **Published numbers are honest** — publish the confusion matrix, the worst misroutes, and
  bootstrap CIs. No "100%" claims. A rollback the process caught is a better artifact than a
  promotion (`PLAN.md` R4).
- **A negative result is a valid phase exit.** If v2 barely beats the v1 heuristics, "when simple
  rules suffice, ship rules" + the ADR *is* the deliverable. Don't chase v3 without error-analysis
  evidence that v2 hit a ceiling (D6).

## Non-goals (ARCHITECTURE.md §5)

No mid-stream model switching (route once per request). No training a generative model — the
classifier is small and discriminative by design. No splitting a conversation across tiers in v1
(D9: first user turn decides the tier).
