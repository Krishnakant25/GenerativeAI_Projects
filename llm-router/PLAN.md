# LLM Load Balancer & Router — Plan of Action

**Prerequisite:** gateway Phases 0–2 complete (core proxy + fallback chains), because the router
dispatches through the gateway's `RoutingStrategy` interface. You can start the router's Phase R1
(data) in parallel with gateway Phases 3–5 — data collection is rate-limit-bound, not effort-bound,
so it benefits from starting early and running in the background.

Same discipline as the gateway: feature branches, PRs, CI green, versioned releases, one published
artifact per phase.

---

## Phase R0 — Scaffold & interfaces (1–2 days)
- Repo init, CI, ADR/postmortem templates (copy the gateway's scaffold).
- Define the `RoutingStrategy` contract with the gateway (request features in → tier + reason out);
  implement `StaticRouter` (always tier X) as the trivial reference implementation.
- **ADR-001: why a discriminative classifier, not an LLM, decides routing** (cost, latency,
  inspectability, trainability on the 2060).

**Exit:** gateway serves traffic through `StaticRouter` via the plugin interface.

## Phase R1 — Difficulty dataset (background task, ~2 weeks elapsed)
- Assemble ~1.5–3k prompts (LMSYS/MT-Bench/GSM8K/HumanEval subsets + alpaca-trivial + your own
  dogfood traffic from the gateway).
- Run every prompt through all four tiers (batched over days — free-tier rate limits set the pace;
  the gateway's quota tracking makes this safe to automate).
- **Judge calibration first:** hand-label ~100 (prompt, answer) adequacy pairs yourself; measure
  Gemini-judge agreement; tune the judge prompt until agreement ≥85%; publish the calibration.
- Label each prompt = cheapest tier judged adequate. Freeze a held-out benchmark split (~400).

**Exit:** labeled dataset + frozen benchmark + published judge-calibration note.
**Artifact:** `docs/dataset.md` — sources, labeling method, judge agreement, class balance.

## Phase R2 — Heuristic router v1 (`v0.1`)
- Feature extractors (tokens, code/math detectors, language, depth) — unit-tested, <10ms.
- Rule-based classifier → policy engine (pure function, exhaustively unit-tested) → dispatch.
- Run the held-out benchmark: publish routing accuracy, underspend/overspend rates, cost vs.
  all-big-model baseline. This is the **baseline report** every later version must beat.

**Exit:** benchmark report published for v1.
**Artifact:** `v0.1` + `docs/benchmark-v1.md`. Even a mediocre number is fine — it exists to be
beaten on a public chart.

## Phase R3 — Learned classifier v2 (`v0.2`)
- Train embedding→logistic/MLP classifier on R1 data (seconds on the 2060); calibrate confidence
  (reliability curve); wire confidence-based tier escalation.
- Same benchmark, same report format → the v1-vs-v2 comparison chart.
- Error analysis: publish the confusion matrix and the 10 worst misroutes with hypotheses.

**Exit:** v2 beats v1 on cost-at-quality on the held-out set (if it doesn't, the analysis of why
is the artifact — that's engineering too).
**Artifact:** `v0.2` + `docs/benchmark-v2.md` + updated public chart.

## Phase R4 — Shadow routing + promote/rollback (`v0.3`) — the differentiator
- Async shadow mirror (sampled %, never user-facing), paired-response store.
- Offline judge scoring job; win-rate/cost/latency deltas with bootstrap CIs.
- Pre-registered promotion criteria in policy YAML; promote/rollback commands; decision log.
- **Run one real cycle on live dogfood traffic:** shadow a candidate (e.g. swap Groq tier model, or
  v2 classifier vs. v1 policy), collect n≥300 pairs, make the promote/rollback call, write it up.

**Exit:** one completed, documented shadow→decision cycle on real traffic.
**Artifact:** `v0.3` + `docs/shadow-cycle-01.md` — the single strongest interview document in
both projects. If the data says *rollback*, celebrate: a rollback the process caught is a better
story than a promotion.

## Phase R5 — The flywheel + routing report (`v1.0`)
- Misroute harvesting: judge-confirmed failures from live traffic → labeled examples → retrain →
  policy `vN+1` → shadow → promote. Run ≥2 full cycles.
- Public **Routing Report** page (rendered into the gateway status page): current policy version,
  benchmark history chart across versions, live cost-savings counter vs. baseline, decision log.
- Final README pass: lead with the measured headline ("−X% cost at −Ypp quality, n=..."), link the
  report, kill superlatives.

**Exit / definition of done for "hirable":**
- benchmark chart spanning ≥3 policy versions with an upward trend (or honest analysis where flat),
- ≥1 promote and ≥1 rollback in the public decision log,
- judge-calibration note published,
- live cost-savings counter running on real traffic,
- a blog/LinkedIn writeup of the shadow-cycle story.

---

## Sequencing with the gateway (combined timeline)
```
Weeks 1–2   Gateway P0–P1 (core proxy)
Weeks 3–4   Gateway P2 (reliability)          ← router R0 interfaces defined here
Weeks 5–6   Gateway P3–P4 (cache, budgets)    ← R1 dataset collection running in background
Weeks 7–8   Gateway P5–P6 (status page, deploy, dogfood begins)
Weeks 9–10  Router R2–R3 (v1 heuristics → v2 learned, benchmarks)
Weeks 11–12 Router R4 (shadow cycle on live dogfood traffic)
Weeks 13+   Router R5 (flywheel cycles) + gateway ops accumulating uptime history
```
~3 months to two production-shaped, mutually reinforcing repos with public numbers.

## Risks & honest mitigations
- **Free-tier quotas throttle dataset labeling** → it's a background batch job by design; the
  gateway's rate-limit orchestration is literally the tool for this (dogfooding story).
- **Judge quality caps everything** → calibration against your own hand labels is Phase R1's first
  step, not an afterthought; publish the agreement number.
- **v2 classifier barely beats heuristics** → plausible and fine: "when simple rules suffice,
  ship rules" is a senior conclusion — write the ADR and let the benchmark chart show it.
- **Not enough live traffic for shadow stats** → dogfood all your other projects through the
  gateway; supplement with benchmark-replay traffic clearly labeled as synthetic in the report.
