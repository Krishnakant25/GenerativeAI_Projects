# ADR-0001: A discriminative classifier, not an LLM, decides routing

- **Status:** accepted
- **Date:** 2026-07-17

## Context

The router must answer one question per request: *which tier can answer this adequately at
the lowest cost?* The obvious modern reflex is to ask an LLM — a small model reading the
prompt and replying `trivial` / `standard` / `complex` / `reasoning`. It needs no training
data, no labeling, and would ship in an afternoon.

The forces pushing back:

- **The router sits on the request path.** Every millisecond it spends is added to every
  request, including the ones it routes to the cheapest tier. The project's own budget is
  <25ms p95 added routing latency (ARCHITECTURE.md §3). A local LLM generating even a
  single token is tens to hundreds of ms on a 2060; a hosted one adds a network round trip
  and a second point of failure.
- **The router's decision is cheaper than the work it's deciding about — or it has no
  reason to exist.** Spending an LLM call to decide whether to spend an LLM call is close
  to self-defeating: on `trivial` traffic, the classifier call could cost more than the
  answer it routes to.
- **This decision must be auditable.** The whole project is a published benchmark plus a
  shadow-deploy loop with judge-scored promote/rollback. That machinery needs a *confidence
  number* that means something — the escalation rule (D8) is "escalate one tier when
  confidence < threshold", and the threshold is tuned on a benchmark. An LLM's "confidence"
  is a token it emitted; it is not calibrated and cannot be made calibrated by asking nicely.
- **The flywheel needs a trainable artifact.** PLAN.md R5 harvests judge-confirmed misroutes
  into labeled examples and retrains. "Retrain" must mean something mechanical and cheap. A
  prompt you edit by hand is not a trainable artifact, and every hand-edit silently
  invalidates every published benchmark that came before it.

## Decision

Routing decisions are made by a **small discriminative classifier** over cheap local
features (token count, code/math detectors, language, conversation depth) plus a MiniLM
embedding — shipped in three benchmarked generations: v1 heuristic rules, v2 an embedding +
logistic head, v3 (only on evidence) a distilled cross-encoder.

An LLM has exactly one role in this project, and it is **off the request path**: the
calibrated judge that scores answer adequacy offline (PLAN.md R1), producing the labels the
classifier trains on. Judging is a task where an LLM is genuinely better than the
alternatives and where latency does not matter. Routing is not that task.

## Consequences

- **Latency budget is comfortable, not fought for.** Feature extraction is <10ms and a
  logistic head over an embedding is ~5ms — and the embedder is shared with the gateway's
  semantic cache, so it costs one model in VRAM, not two.
- **Confidence is a real probability**, so the escalation rule (D8) and the reliability
  curve in R3 are meaningful, and the asymmetric-cost argument (routing up costs cents,
  routing down costs a wrong answer) can actually be implemented rather than gestured at.
- **We accept a labeling burden.** The classifier cannot exist before the R1 dataset does,
  which is why R1 is a two-week background job and the longest pole in the plan. An LLM
  router would have needed none of it. This is the real cost of the decision.
- **We accept a cold-start ceiling.** A prompt-based router generalizes to a brand-new kind
  of traffic on day one; our classifier only knows the distribution it was trained on. The
  mitigation is the flywheel (R5) — but it is a mitigation, not a denial.
- **The classifier is inspectable.** A misroute can be traced to features and a decision
  boundary and written up in a postmortem. "The LLM said complex" is not a root cause.
- **Every version is comparable.** Retraining produces a versioned artifact benchmarked on a
  frozen held-out split, which is what makes the cross-version chart in R5 honest.

## Alternatives considered

**Small LLM (e.g. llama3.2:3b) prompted to classify.** Rejected on latency (tens to hundreds
of ms on the request path), on cost inversion for trivial traffic, and — decisively — on the
absence of calibrated confidence and a trainable artifact. It also makes the tempting failure
mode too easy: hand-editing the prompt until the benchmark improves, which is overfitting
with extra steps and no version history.

**Frontier LLM as router.** Rejected outright: paying Gemini to decide whether to pay Gemini
inverts the project's entire premise. It survives only as the *offline labeler* feeding R1.

**Embedding nearest-neighbor against a labeled prompt bank.** Genuinely attractive — no
training step, and new examples are added by insertion, which suits the flywheel. Rejected as
the primary mechanism because its confidence (a similarity score) calibrates poorly across
different regions of prompt space, and its cost grows with the bank. Kept in mind as a
fallback if v2's error analysis shows the logistic head failing specifically on
near-duplicate traffic.

**Regression to a continuous difficulty score** (DECISIONS.md D3c). Elegant — thresholds
become tunable without retraining. Rejected for v1: it is harder to label (humans agree on
"this needs a big model" far more than on "this is 0.72 difficult") and harder to explain in
the report, and D3's four classes map 1:1 to the four tiers we actually have.
