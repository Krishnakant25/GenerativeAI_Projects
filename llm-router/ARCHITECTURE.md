# LLM Load Balancer & Router — Product Architecture

> **One-liner:** A router that classifies every incoming request and dispatches it to the cheapest
> model that can handle it — trivial → local Llama, medium → Groq free tier, hard → Gemini — with
> shadow routing to safely test candidate models on live traffic before promoting them.

**Positioning:** small-scale rebuild of the model-routing category (Martian, NotDiamond,
OpenRouter auto-router). The differentiator you can win on: a **published routing-accuracy report**
and a real **shadow-deploy → evaluate → promote/rollback** workflow — the production ML deployment
pattern, demonstrated end to end.

**Relationship to the gateway:** this ships as a `RoutingStrategy` plugin for
`../llm-gateway-slo` (which handles auth, budgets, fallbacks, tracing), but is developed and
benchmarked as its own repo with its own story. Standalone mode (thin FastAPI wrapper) exists for
demos so the router is evaluable without the gateway.

---

## 1. Product surface

- **Drop-in routing:** client sends `model: "auto"` to the OpenAI-compatible endpoint; the router
  picks the tier. Response metadata reports which model served it and why (`routing_reason`).
- **Routing policy as versioned config:** the tier ladder, thresholds, and classifier version are
  one YAML file; every change is a tracked deploy with canary/shadow support.
- **Routing-accuracy report (public):** on a labeled benchmark — how often did the router pick a
  model that answered correctly at the lowest viable cost? Published per policy version.
- **Cost dashboard:** $ (and tokens) saved vs. an "everything to the big model" baseline, computed
  over real traffic — the headline product metric.
- **Shadow console:** live comparison of incumbent vs. candidate policy/model on mirrored traffic,
  with judge-scored win rates and a promote/rollback button (decisions logged).

---

## 2. System architecture

```
                       ┌───────────────────────────────────────────────────────┐
 request (model=auto) ─▶  ROUTER                                               │
                       │                                                       │
                       │  ① Feature extraction                                 │
                       │     tokens, code/math detectors, language,            │
                       │     embedding (MiniLM, local GPU)                     │
                       │                                                       │
                       │  ② Difficulty classifier            ┌──────────────┐  │
                       │     v1: heuristic rules             │ POLICY (YAML) │  │
                       │     v2: embedding + logistic head   │ tier ladder,  │  │
                       │     v3: distilled cross-encoder     │ thresholds,   │  │
                       │     → {trivial, standard, complex,  │ overrides,    │  │
                       │        reasoning} + confidence      │ version       │  │
                       │                                     └──────────────┘  │
                       │  ③ Policy engine                                      │
                       │     class+confidence → tier; low-confidence →         │
                       │     escalate one tier (cheap insurance);              │
                       │     capability overrides (vision→Gemini, etc.)        │
                       │                                                       │
                       │  ④ Dispatch (via gateway fallback chains)             │
                       │       trivial  → ollama/llama3.2 (local, $0)          │
                       │       standard → groq free tier                       │
                       │       complex  → gemini-2.5-flash                     │
                       │       reasoning→ gemini-2.5-pro / best free           │
                       │                                                       │
                       │  ⑤ Shadow mirror (async, sampled X%)                  │
                       │     same request → candidate model/policy;            │
                       │     paired responses stored, NEVER user-facing        │
                       └──────────────┬────────────────────────────────────────┘
                                      │
                    ┌─────────────────┴──────────────────────┐
                    │ OFFLINE EVALUATION LOOP                 │
                    │ paired responses → LLM judge (calibrated│
                    │ vs. human labels) → win-rate + cost +   │
                    │ latency deltas → promote / rollback     │
                    │ decision (logged, reversible)           │
                    │                                         │
                    │ misroutes (judge: cheap model failed) → │
                    │ labeled training data → retrain         │
                    │ classifier → next policy version        │
                    └─────────────────────────────────────────┘
```

### ① Feature extraction
Cheap, local, <10ms: token count, code-block/math detectors, question-type patterns, language,
conversation depth, and a MiniLM embedding (shared with the gateway's cache embedder — one model
in VRAM, two uses).

### ② Difficulty classifier — three generations, each a benchmarked release
- **v1 heuristics:** rules on the extracted features. Ships first; becomes the published baseline
  everything must beat.
- **v2 embedding classifier:** logistic regression / small MLP head on MiniLM embeddings, trained
  on a labeled difficulty dataset (see §3). Trains in seconds on the 2060; inference ~5ms.
- **v3 distilled classifier (stretch):** fine-tuned small cross-encoder (DistilBERT-class) distilled
  from a frontier-model labeler. Only if v2's ceiling is demonstrably hit — chasing v3 without that
  evidence is boasting; skipping it *because v2 sufficed* is engineering (write the ADR either way).

Classifier outputs class + confidence. **Confidence is load-bearing:** low-confidence requests
escalate one tier — misrouting-up costs cents, misrouting-down costs a wrong answer. This
asymmetric-cost framing is the interview story.

### ③ Policy engine
Pure, deterministic, unit-testable function: `(class, confidence, capabilities, policy) → tier`.
Capability overrides (vision, long-context, JSON-mode) trump difficulty. Policy YAML is versioned;
the engine logs `routing_reason` into every trace.

### ④ Dispatch
Through the gateway's provider adapters and fallback chains — the router decides *which tier*,
the gateway guarantees *the tier answers*. Clean separation, two clean resume stories.

### ⑤ Shadow routing & the promote/rollback loop (the differentiator)
- Mirror a sampled X% of live traffic to a candidate (new model, new policy version, or new
  classifier) **asynchronously** — user latency unaffected, user never sees shadow output.
- Paired (incumbent, candidate) responses scored offline by an **LLM judge** (free-tier Gemini)
  whose agreement with ~100 human-labeled pairs is measured and published first — an uncalibrated
  judge is a rubber stamp, and interviewers know it.
- Promotion criteria are pre-registered in the policy file (e.g. "win-rate ≥ 48% at ≥30% cost
  reduction, n ≥ 300 pairs"). Decisions (promote/rollback) are one-click, logged, reversible.
- Every judge-confirmed misroute becomes a labeled training example → classifier retrain →
  policy `vN+1` → shadow again. **This closed loop is the whole point of the project.**

---

## 3. Data & benchmarks

**Difficulty dataset (~1.5–3k prompts):** mix public sources (LMSYS-chat subsets, MT-Bench,
GSM8K easy/hard splits, HumanEval, alpaca-style trivial instructions) + your own dogfood traffic.
Label = *cheapest tier whose answer the judge (calibrated) scores as adequate*, established by
running each prompt through all tiers once (free APIs, batched over days to respect rate limits).
This dataset is itself a publishable artifact.

**Routing-accuracy benchmark (held-out, ~300–500 prompts):** per policy version, publish —
- routing accuracy (picked a tier that answered adequately),
- overspend rate (picked pricier than needed) vs. **underspend rate (picked cheaper and failed — the
  one that hurts)**,
- answer-quality delta vs. all-big-model baseline,
- cost per 1k requests vs. baseline (the headline: e.g. "−61% cost at −2pp quality"),
- p95 added routing latency (<25ms target).

**Honesty rules:** publish the confusion matrix and the worst failures with analysis; never claim
100% anything; report confidence intervals on the win rates (bootstrap over the eval set).

---

## 4. Technology choices (defaults — final call yours, see DECISIONS.md)

| Concern | Default | Why |
|---|---|---|
| Serving | plugin package for the gateway + thin standalone FastAPI | one codebase, two modes |
| Embedder | MiniLM (shared with gateway cache) | one GPU model, ~5ms |
| Classifier v2 | scikit-learn head on embeddings, versioned with skops/joblib | trains in seconds, fully inspectable |
| Judge | Gemini 2.5 Flash free tier, calibrated vs. human labels | strongest free judge; calibration published |
| Shadow store | same trace DB as gateway (paired-response table) | one observability plane |
| Tiers (initial) | ollama/llama3.2:3b → groq llama-3.3-70b → gemini-2.5-flash → gemini-2.5-pro | $0 ladder spanning real capability gaps |
| Dashboards | rendered into the gateway status page | one public URL tells both stories |

## 5. Non-goals
- No per-token streaming-time model switching (route once per request; document why).
- No training a generative model — the classifier is discriminative and small by design (ADR: why
  a 22M-param head beats a 1B LLM for this job — cost, latency, inspectability).
- No multi-turn conversation splitting across tiers in v1 (sticky routing per conversation;
  revisit later).

## 6. The resume line this project is built to produce
> "Built an LLM request router that cut inference cost 60%+ vs. big-model-only baseline at <2pp
> quality loss (published benchmark, n=500), with shadow-deploy + judge-scored promote/rollback —
> classifier retrained on misroutes harvested from live traffic."

Every architectural choice above exists to make that sentence true and *defensible under
interview cross-examination*.
