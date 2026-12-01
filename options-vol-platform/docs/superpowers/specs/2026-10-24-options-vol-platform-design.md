# Options Vol Platform — Design

Status: **DRAFT for approval.** Nothing is built until this is approved.
Owner: Krishna Kant Sahu. Written 2026-10-24.

## 1. Intent and why

Krishna is an applied AI engineer (LLM fine-tuning, RAG, agents; causal-discovery project already
shipped) targeting three kinds of role: **Forward Deployed Engineer (FDE)**, **quant-flavored AI**,
and **AI at a fintech**. His resume is strong on LLM work and has no derivatives/volatility
content, no deep-learning-for-numerics content, and no end-to-end customer-engagement evidence.

This project closes those gaps in one connected body of work, and — more important than the
artifact — it is a **learning vehicle**. He wants to understand each concept well enough to
explain it at a whiteboard, not just to have code that runs. Quality and relevance beat speed;
there is no deadline.

It has two deliverables that can be shown separately or together:

1. **The product** — an options pricing, volatility and risk platform with a serious AI track.
   Shown alone for quant / fintech-AI roles.
2. **The client engagement** — a simulated forward-deployed engagement that deploys the product
   for a fictional client, with the full paper trail an FDE produces. Shown together with the
   product for FDE roles.

## 2. Working method (this is part of the design)

Every phase follows the same loop. The assistant is a teacher first and a builder second.

1. **Learn** — assistant teaches the concept: intuition, the maths derived step by step, a tiny
   worked example. Saved as a lesson file (`lessons/NN-topic.md`) so Krishna ends with his own
   notes.
2. **Ready check** — Krishna explains it back or answers a few short questions. *He* decides when
   he is ready; the check exists only to close gaps.
3. **Build** — Krishna writes the code; the assistant explains and reviews as he goes. If he is
   stuck or lost, the assistant writes it, with a line-by-line explanation. Nothing may become a
   black box.
4. **Verify** — every component is tested against an independent reference (closed form,
   another method, or a trusted library). Passing tests are the definition of "works".
5. **Checkpoint** — a short interview-ready summary: the two-minute explanation and the likely
   follow-up questions.

**What the implementation plan is:** a **coaching curriculum**, not a build-it-for-me task list.
Per phase it lists: lesson, ready-check questions, exercises, build tasks with Krishna's coding
time as the critical path, and the verification tests. The assistant writes code itself only when
Krishna asks or is stuck. Little here is parallelisable; the plan should not pretend otherwise.

**The client event script is never written into the shared plan or the repo.** The assistant
holds it privately and reveals each event only when it fires; afterwards the event and its
resolution are recorded in `engagement/paper-trail/`. The same goes for the hidden messiness of
the client's data (see section 8).

## 3. Goals, non-goals, anti-goals

**Goals**
- Krishna can derive and explain Black-Scholes, Greeks, implied vol, Monte Carlo variance
  reduction, Heston, calibration, vol-surface arbitrage, neural surrogates and deep hedging.
- A product repo section that a stranger can clone, run and verify, with measured results.
- An engagement section showing real FDE artifacts, not decoration.
- Honest, quantified claims on the resume (e.g. surrogate speedup and error in vol points).

**Non-goals**
- Not a trading system: no live order routing, no real money, no claim of alpha.
- Not desk-grade market data: free snapshot data is noisy, and results will say so.
- Not a general-purpose quant library; scope is what the phases below need.

**Anti-goals (a failure even if it technically works)**
- Code Krishna cannot explain.
- The LLM doing arithmetic instead of calling the engine.
- Benchmarks without a reference, or claims the data cannot support.
- The client engagement leaking client-specific hacks into the product internals.

## 4. Constraints

- **Hardware:** i7-9750H, 16 GB RAM, RTX 2060 with 6 GB VRAM, ~51 GB free on D:. Everything runs
  locally except SFT/DPO fine-tuning, which runs on **Colab** (free T4) or Kaggle. The fine-tuned
  model is exported to GGUF and served locally via Ollama.
- **Existing Ollama models:** qwen2.5:7b is the default dev model for the copilot (fits 6 GB at
  4-bit); qwen3.5:9b spills to RAM and is slow.
- **Data:** free sources only (yfinance, public rates, Fama-French). No history for option chains,
  so a **daily snapshot collector** builds our own dataset over time.
- **Storage:** datasets and models live on D:, not C: (C: has ~31 GB free).
- **Repo:** lives as a **sub-folder** of the existing repo
  `Krishnakant25/GenerativeAI_Projects`, locally at
  `D:\GenAI_udemy\Git_Projects\options-vol-platform\`. No dedicated repo. The working tree has many
  unrelated uncommitted changes from other projects, so commits must stage only this folder's
  paths, and only when Krishna asks.
- **CI (my call):** GitHub Actions with a path filter scoped to `options-vol-platform/**`, as the
  sibling `causal-engine-tests.yml` does. CI runs the fast tests (CPU, seconds to a few minutes).
  Slow tests (Monte Carlo convergence at scale, surrogate training, deep-hedging runs, LLM evals)
  carry a pytest marker and run locally or on Colab, with results recorded in the repo. CI never
  assumes a GPU.
- **Conventions:** match sibling projects (`llm-router`, `llm-gateway-slo`): `CLAUDE.md`,
  `PLAN.md`, `ARCHITECTURE.md`, `DECISIONS.md` (ADRs under `docs/decisions/`), `pyproject.toml`,
  `src/`, `tests/`, ruff (line length 100, rules E/F/I/UP/B/SIM), pytest.

## 5. Markets (decided by Krishna; sequencing is my reading)

Krishna wants the major markets included, without letting data problems block the maths.
**My reading:** US data first (easy data, so the engine is proven correct), then NIFTY and
BANKNIFTY added as an adapter. In the engagement, adding NIFTY/BANKNIFTY weekly expiries is one
of the client's change requests.

**Exercise style (my call, please check):** the core engine prices **European** options, which
the maths in P1–P8 assumes. SPY options are American-style, so the core's primary US dataset is
the **S&P 500 index (^SPX) via yfinance**, which is European and cash-settled, alongside SPY. SPY
is used as the lesson on American exercise, dividends and early-exercise error (a short P1/P2
lesson), not as the calibration target. NIFTY and BANKNIFTY options are also European, so the
adapter needs no exercise-style change.

**NIFTY/BANKNIFTY data (my call):** try NSE's public end-of-day F&O files (bhavcopy) first. If
that proves unreliable, generate synthetic chains from a known Heston surface with injected noise
and gaps. Either way the adapter interface is the same and the source is stated honestly in
results.

## 6. Layout

```
options-vol-platform/
  CLAUDE.md  PLAN.md  ARCHITECTURE.md  DECISIONS.md  README.md
  lessons/                  # one teaching note per phase (Krishna's study notes)
  docs/decisions/           # ADRs
  docs/superpowers/specs/   # this design
  product/                  # installable package: quant core, AI track, API, MCP, UI, evals
    pyproject.toml  src/volplatform/  tests/
  engagement/               # depends on product via `pip install -e ../product`
    pyproject.toml  src/client_adapters/  tests/
    paper-trail/            # brief, discovery, scope, CR log, security review, postmortem, UAT, runbook
```

**Boundary rule (my call):** `engagement/` imports `product/`; `product/` never imports or mentions
`engagement/` or the client. Client-specific needs enter the product only through documented
extension points (adapters, config), and the "field-to-product memo" records what should become
a product feature. This mirrors real FDE practice: a core platform plus customer deployments that
must not fork it.

## 7. Phases — product

Each phase = Learn → Ready → Build → Verify → Checkpoint. Order is deliberate; later phases depend
on earlier ones.

| # | Phase | What is built | Verified against |
|---|-------|---------------|------------------|
| P0 | Scaffold | Layout, tooling, CI, ADR-0001 | `pytest`, `ruff` green |
| P1 | Black-Scholes and Greeks | Closed form; finite-difference Greeks | Greeks vs. finite differences; put-call parity |
| P2 | Implied volatility | Newton + bisection fallback solver; smile intuition | Round-trip price → IV → price |
| P3 | Monte Carlo | GBM pricing, antithetic + control variates, convergence study | Closed form within confidence intervals |
| P4 | Heston | QE-scheme simulation; characteristic-function Fourier pricing | Simulation vs. Fourier agree; reduces to BS when vol-of-vol → 0 |
| P5 | Data pipeline | Option-chain snapshot collector, quality checks, DuckDB/Parquet store (SPY) | Schema/quality tests; reproducible snapshots |
| P6 | Calibration | Fit Heston to chains with a classical optimiser; instability study | Recover known parameters from synthetic data |
| P7 | Vol surface and arbitrage | SVI/SSVI fit; calendar and butterfly checks; quote cleaning | Synthetic arbitrage cases detected; clean surfaces pass |
| P8 | Neural surrogate | Synthetic data generation, MLP surrogate of IV grid, differentiable (autograd) calibration, deep ensembles, out-of-range detection | Error in vol points vs. Fourier pricer; speedup vs. P6 |
| P9 | Deep hedging | Network hedging policy on simulated Heston paths with costs | Compared to delta hedging on identical paths |
| P10 | Risk engine | Book-level Greeks, spot x vol scenario grids, VaR, P&L attribution | Aggregates equal sum of legs; attribution reconciles |
| P11 | Service layer | FastAPI service, job scheduling, caching, versioned models, audit log, simple UI (surface viewer, scenarios) | API contract tests |
| P12 | Risk copilot | LLM agent over an **MCP server** exposing the engine; LLM never computes numbers; evaluation set | Tool-call accuracy, numeric faithfulness, refusal behaviour |
| P13 | Fine-tuned copilot | SFT then DPO of a small model (Qwen 1.5B/3B) on Colab for tool use and refuse-or-clarify behaviour; GGUF to Ollama | Same eval set as P12 vs. local 7B and a large API model |
| P14 | *Stretch:* parameter uncertainty | Simulation-based inference with normalizing flows over Heston parameters | Posterior coverage on synthetic data |

P14 is optional. P13's comparison against a large API model costs a few dollars; the fallback is
comparing against local qwen3.5:9b.

**Snapshot collector timing (my call):** a minimal collector skeleton is pulled forward to right
after P1 and scheduled daily on this machine (Windows Task Scheduler) so real history builds
while the maths phases run. P5 hardens it (quality checks, schema, store). P6/P7 do not depend on
accumulated history: their pass criteria use synthetic data with known answers, and real chains
are used for demonstration with whatever exists (aim: two or more weeks).

**P13 training data (my call):** generated programmatically from the engine itself. Tool-call
examples come from templated desk questions (paraphrased by local models) with ground-truth tool
calls. Preference pairs are built from engine truth: correct tool use or a clarifying question
or refusal ("chosen") versus a hallucinated number or wrong tool ("rejected"). No API budget is
needed for training. The optional large-API comparison is the only API spend.

**Pass thresholds (my calls, recorded as ADRs and tunable if evidence says so):**

| Phase | Pass criterion |
|-------|----------------|
| P3 | Monte Carlo price within 3 standard errors of closed form across a test grid |
| P4 | Simulation vs. Fourier price within 3 standard errors; Heston reduces to BS as vol-of-vol → 0 |
| P6 | Fitted surface reproduces the synthetic IVs to RMSE below 0.1 vol point; parameters compared only on identifiable combinations, with non-recovery of the rest reported as a finding |
| P8 | Mean absolute IV error below 0.1 vol point and max below 0.5 vol point on in-range test grids; at least 100x faster than the P6 calibrator; out-of-range inputs flagged |
| P9 | No target outcome. Fair comparison reported whichever way it falls; the stop rule is that the comparison uses identical paths, costs and risk measure |
| P12/P13 | Set after the baseline run: first measure the local 7B baseline on the eval set, then fix the target in an ADR before any fine-tuning |

## 8. Phases — client engagement

A **simulated** client: a fictional mid-size Indian prop desk trading NIFTY options (final persona
details are the builder's job). The assistant plays four stakeholders — head trader, risk manager,
IT/security lead, sceptical CTO — in character, and holds an event script that Krishna does not
read ahead of time. Events fire at product milestones.

| # | Stage | Trigger | Output |
|---|-------|---------|--------|
| E0 | Discovery and scoping | After P2 | Discovery notes, scope doc, success and acceptance criteria |
| E1 | Integration | After P5 | Adapters for the client's messy broker CSVs and contract-note PDFs; Excel export the risk team insists on |
| E2 | Constraints and deployment | After P11 | Air-gapped single-tenant Docker Compose; secrets handling; security review (the "data cannot leave our premises" requirement is what justifies the local, fine-tuned model) |
| E3 | Change requests | Scripted, mid-build | NIFTY/BANKNIFTY weekly expiries; a committee deadline; CR log and decision log |
| E4 | Incident | After E2 | Data feed breaks on expiry day; debug, fix, blameless postmortem |
| E5 | Acceptance and handover | After P13 | UAT against agreed criteria; runbook; field-to-product memo |

**Client data (my call):** the client's broker CSVs and contract-note PDFs are **synthetic,
generated by the assistant**, with realistic and deliberately undisclosed messiness (inconsistent
column names, date formats, broker-specific quirks, a malformed PDF or two). Krishna discovers
the problems the way an FDE would. The generator lives outside `engagement/` source until the
relevant stage, then its output is committed as fixtures.

**E2 and the model (my call):** E2 deploys the copilot with the **stock local model** (qwen2.5:7b
via Ollama) inside the air-gapped Compose stack. The fine-tuned model from P13 is swapped in at
E5 as an upgrade, which is itself a realistic deployment event. E4 follows E2; E5 follows P13.

Engagement artifacts are real documents in `engagement/paper-trail/`, written by Krishna with
assistant review, not generated filler.

## 9. Success criteria

- Every phase's verification passes in CI.
- Each phase has a lesson file and a checkpoint summary Krishna can deliver without notes.
- P8 reports surrogate error (vol points) and speedup versus the classical calibrator, with
  stated limits of free data.
- P9 reports a fair comparison with delta hedging, whichever way it comes out.
- P12/P13 report tool-call accuracy, numeric faithfulness and refusal rate on a fixed eval set.
- `product/` runs standalone with no reference to the client.

## 10. Left to the builder

Library choices (NumPy/SciPy/Numba, PyTorch, FastAPI, DuckDB, UI framework), exact network
architectures and hyperparameters, test-data design, the MCP tool surface, client persona details,
and the event script. Choices made should be recorded as ADRs.

## 11. Calls I made (please check)

- Single sub-folder with `product/` and `engagement/` rather than two repos (your decision to use
  the existing repo; the internal split is mine).
- Folder name `options-vol-platform`.
- SPY first, NIFTY/BANKNIFTY as an adapter and change request.
- qwen2.5:7b as the default dev model for the copilot.
- Lessons stored as markdown in the repo as study notes.
- P14 (flows) is optional and last.
- **Core prices European options; primary US dataset is ^SPX, with SPY as the American-exercise
  lesson.** This slightly refines "SPY first" and is the item most worth checking.
- The implementation plan is a coaching curriculum; the event script and the client data's
  messiness stay hidden from you until they fire.
- NIFTY/BANKNIFTY from NSE bhavcopy, falling back to synthetic chains.
- Collector skeleton pulled forward to right after P1, scheduled daily.
- Pass thresholds in section 7 (P12/P13 targets are set after a baseline run).
- Client data is synthetic and generated by the assistant; E2 uses the stock local model and the
  fine-tuned one arrives at E5.
- P13 training data is generated from the engine; API spend is limited to the optional comparison,
  with a local fallback.
- CI is path-scoped and fast-only; slow tests are marked and run locally or on Colab.
