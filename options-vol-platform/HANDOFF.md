# Options Vol Platform — Project Handoff

> **Update 2026-11-29:** the method changed. Krishna asked to build the whole product in one
> go (Claude writes the code, discussion at the end), adding Rust (compute core) and OCaml
> (typed payoff DSL). Part 1 is built and tested; see `CLAUDE.md` and `PLAN.md` for current
> state. Sections below describe the original coaching plan and are kept for history.

Written 2026-11-14. Paste or point a new chat at this file to resume with full context.

## 0. Quick reference

| | |
|---|---|
| **Origin session ID** | `aee6cf73-114b-4b23-89e1-72a5118dae5b` |
| **Session transcript** | `C:\Users\Krishna Kant Sahu\.claude\projects\D--VAIA-Assignmentr-MAIN-FIles-DPO-Training\aee6cf73-114b-4b23-89e1-72a5118dae5b.jsonl` (session was started from `D:\VAIA_Assignmentr\MAIN_FIles\DPO_Training`; the project itself lives elsewhere, below) |
| **Project folder** | `D:\GenAI_udemy\Git_Projects\options-vol-platform\` |
| **GitHub repo** | `Krishnakant25/GenerativeAI_Projects` (existing monorepo; this project is a **sub-folder**, not its own repo) |
| **Owner** | Krishna Kant Sahu (Applied AI Engineer, Bangalore) |
| **Status** | Design approved. Plan written. Lesson 0 delivered. **No code written. Nothing committed.** |
| **Next action** | Krishna does the Lesson 0 ready check (section 12 of the lesson); then Task 1 (scaffold), then Lesson 1 |

To refer back to the original conversation from a new chat: tell Claude the session ID above, or
open the transcript file. The key decisions are all recorded below, so the transcript is only
needed for the exact wording.

---

## 1. Who Krishna is and what he wants

**Resume (D:\Resume\Krishna_kant_AI_resume.docx):** Applied AI Engineer at Vaia Investment Advisory
LLP since Jun 2026 (SFT and DPO fine-tuning for a sustainability-focused finance LLM; synthetic
Q&A generation and evaluation across 54 categories). Earlier: AI automation developer (n8n +
Gemini). Existing projects:
- Cross-Asset Causal Discovery Engine (Granger, PC algorithm, HMM, local Ollama LLM, FastAPI,
  Streamlit)
- MemoryOS (LangGraph, Mem0, ChromaDB, prompt-injection firewall)
- Financial LLM Fine-Tuning and AWS Bedrock benchmark (LoRA/PEFT, Unsloth)
- NL-to-SQL BI assistant (LangChain, Groq)

Skills: LangChain/LangGraph, MCP, RAG and hybrid search, LoRA/PEFT, RAGAS, AWS Bedrock, FastAPI,
Docker. Education: B.E. Civil Engineering (2023). Certifications: Anthropic Academy Claude AI
Developer, IBM AI Engineering.

**Targets:** (1) Forward Deployed Engineer (FDE), (2) quant-flavored AI roles, (3) AI at a fintech
as a fallback. He is currently learning FDE concepts.

**Gaps identified in his resume (my analysis, which he accepted):** no derivatives or volatility
content; no deep learning for numerical methods; no real quant rigor (backtesting, risk,
calibration); no end-to-end customer-engagement evidence; limited production hygiene (CI, tests).

**What he asked for:** production-level, in-depth projects combining quant finance with AI that
also **teach him the subject** (not just apps), runnable on his machine (or Colab if required),
where he learns the concepts *and* the product suite, with FDE learnings built in. He wants
quality over speed, "as much time as required."

**His preferences:**
- A phase-by-phase method: teach the concept first, then code. He writes the code once he's ready;
  the assistant explains as he goes and writes it for him only if he's stuck, with a line-by-line
  explanation.
- He wants lesson content delivered **all at once** so he can read through it.
- Saved memory (feedback): when explaining a concept, structure it as **What / Why / How / Types
  (if any) / Industry standards**, plain language, small snippets, tied to the four gates
  (Contract, Async, Service, Ship) from his FDE course slides where relevant. *Lesson 0 was written
  before this preference was saved and uses a different structure (a map, then numbered sections,
  exercises, a ready check). Consider whether later lessons should adopt the What/Why/How/Types/
  Industry-standards headings; ask him.*

## 2. How we got here (the discussion before the project started)

1. Krishna asked for resume-boosting, production-grade quant-plus-AI projects with each project's
   problem and requirements explained. I read his resume and checked his machine.
2. **Machine:** i7-9750H, 16 GB RAM, RTX 2060 (6 GB VRAM), Python 3.11.9, ~51 GB free on D: and ~31
   GB on C:. Ollama models already installed: qwen3.5:9b, gemma4:12b, gemma2:9b, qwen2.5:7b,
   hermes3:8b, llama3.2:3b, qwen2.5:1.5b, qwen3-embedding (8b and 0.6b).
3. **First proposal** (a backtesting/risk engine, an SEC-filing-to-signal agent, a portfolio
   copilot, an ESG alpha study) was rejected: "not good enough, I want in-depth projects that
   teach me the subject."
4. **Second proposal** offered four subject-driven projects: A. market microstructure and a market
   maker; B. derivatives and volatility (pricing, calibration, neural surrogate); C. portfolio
   construction with LLM views; D. conformal forecasting. He chose **B** and asked for elaboration.
5. He then asked what AI techniques B teaches. The answer was classical deep learning for
   scientific computing (surrogate modelling, synthetic data design, autograd, inverse problems,
   arbitrage-aware losses, uncertainty and out-of-distribution detection), not LLM work.
6. He said B was still "the ML side" and wanted more depth in the AI, plus the product suite and
   FDE learnings. I proposed **segments to mix**: quant core, ML, LLM/agent, product engineering
   and FDE layers, with example mixes (FDE-heavy, quant-heavy, full platform).
7. He said the earlier quant core (the eight stages of B) was fine and he wanted to go deeper on
   AI and add "as much of an FDE's life as possible." I proposed a deeper AI track (surrogate done
   seriously, deep hedging, a risk copilot over MCP, and SFT+DPO of a small model) plus a
   **simulated client engagement**.
8. He asked whether it was doable on this machine. Answer: everything runs locally except SFT/DPO
   fine-tuning, which goes to Colab (free T4) or Kaggle, then GGUF to Ollama.
9. He approved the **two-segment structure**: a standalone product, and an engagement layered on
   top that depends on it. He decided the markets: **include major ones (NIFTY/BANKNIFTY and SPY)**
   and don't let data problems block the maths.
10. He chose the repo location (sub-folder of the existing GitHub repo, local clone at
    `D:\GenAI_udemy\Git_Projects`) and the phase-by-phase teach-then-code method.
11. I wrote the design, a reviewer subagent read it cold and raised seven questions, I settled them
    as marked "calls," and **Krishna approved**. I then wrote the implementation plan and Lesson 0.

## 3. What we are building

A two-part portfolio piece, aimed at quant-flavored AI, fintech AI and FDE roles.

### 3a. The product: an options pricing, volatility and risk platform with a serious AI track

A standalone, installable package (`product/`), runnable by a stranger with no client reference.

**Quant core (Part 1 detail is planned; Part 2+ is outlined):**
- Black-Scholes pricer and closed-form Greeks, cross-checked with finite differences and QuantLib
- Implied-volatility solver (Newton with bisection fallback)
- Monte Carlo pricer with antithetic and control variates and a convergence study
- Heston stochastic-volatility model: Fourier (characteristic-function) pricing and Andersen QE
  simulation, verified against each other
- Option-chain data pipeline: daily snapshot collector, quality flags, DuckDB/Parquet store
- Calibration of Heston to real chains with a classical optimiser, plus an instability study
- Vol-surface fitting (SVI/SSVI) with static-arbitrage checks (calendar and butterfly) and quote
  cleaning

**AI track:**
- **Neural surrogate:** an MLP trained on millions of synthetic Heston surfaces that predicts an
  implied-vol grid; differentiable (autograd) calibration; deep ensembles for uncertainty; flags
  inputs outside the training range. Benchmarked on error (vol points) and speed against the
  classical calibrator.
- **Deep hedging:** a network learns a hedging policy on simulated Heston paths with transaction
  costs; compared with delta hedging on identical paths.
- **Risk engine and service:** book-level Greeks, spot x vol scenario grids, VaR, P&L attribution;
  FastAPI service, scheduled jobs, caching, versioned models, audit log, simple UI.
- **Risk copilot:** an LLM agent that answers desk questions by calling the engine through an **MCP
  server**; the LLM **never does arithmetic**; evaluated on tool-call accuracy, numeric
  faithfulness and refusal behaviour.
- **Fine-tuned copilot:** SFT then DPO of a small model (Qwen 1.5B/3B) on Colab for tool use and
  "ask a clarifying question or refuse instead of inventing a number"; exported to GGUF and served
  via Ollama; compared with the local 7B and optionally a large API model.
- **Stretch (optional, last):** simulation-based inference with normalizing flows for a
  *posterior* over Heston parameters.

### 3b. The client engagement: a simulated forward-deployed engagement

A fictional mid-size Indian prop desk trading NIFTY options. Layered on the product, depending on
it via `pip install -e ../product`, never modifying its internals. The assistant plays four
stakeholders in character (head trader, risk manager, IT/security lead, sceptical CTO) and holds a
private event script. **The script and the client data's messiness are deliberately hidden from
Krishna and are not in any repo file or plan.** Stages E0–E5 (discovery and scoping, integration,
air-gapped deployment and security review, change requests, an incident and postmortem,
acceptance and handover) produce a real paper trail in `engagement/paper-trail/`. For FDE roles
both parts are shown; for quant or fintech roles, the product alone.

**Boundary rule:** `engagement/` imports `product/`, never the reverse. Client-specific needs
enter the product only through documented extension points, and a "field-to-product memo" records
what should become a product feature.

## 4. Decisions made (and who made them)

**Krishna's decisions:**
- Project B (derivatives and vol) as the base, with a deeper AI track and a simulated FDE
  engagement
- Two segments: standalone product plus engagement
- Include major markets (NIFTY/BANKNIFTY and SPY); don't let data problems block the maths
- Sub-folder of the existing repo `Krishnakant25/GenerativeAI_Projects`, locally at
  `D:\GenAI_udemy\Git_Projects\`
- Teach-first method; he codes; the assistant writes if he's stuck
- Approved the design and the implementation plan

**My calls (Krishna approved the document containing them; the ones marked * are worth re-checking):**
- \* **Core prices European options only.** Primary US dataset is **^SPX** (European,
  cash-settled); SPY is taught as the American-exercise lesson. This refines "SPY first."
- NIFTY/BANKNIFTY from NSE bhavcopy, falling back to synthetic chains
- Folder name `options-vol-platform`; single sub-folder with `product/` and `engagement/`
- qwen2.5:7b as the default dev model for the copilot
- Daily snapshot collector pulled forward to right after Phase 1 (Windows Task Scheduler), so real
  history builds early; calibration phases don't depend on it
- Pass thresholds: Monte Carlo and Heston agree within 3 standard errors; calibration RMSE under
  0.1 vol point on synthetic data; surrogate mean absolute IV error under 0.1 vol point (max under
  0.5) and at least 100x faster than the classical calibrator; deep hedging has no target outcome,
  the fair comparison is the result; copilot targets are set after a baseline run
- Client data is synthetic and generated by the assistant, with undisclosed messiness
- E2 deploys with the stock local model; the fine-tuned model arrives at E5
- Fine-tuning data is generated programmatically from the engine; API spend is limited to an
  optional comparison, with a local fallback
- CI is path-scoped to this folder and runs fast tests only; slow tests are marked and run locally
  or on Colab

## 5. The phases

Every phase: **Learn → Ready check → Build → Verify → Checkpoint.** Each is verified against an
independent reference.

| # | Phase | Part | Status |
|---|-------|------|--------|
| P0 | Scaffold, CI, ADR-0001, Lesson 0 | 1 | Lesson 0 written; scaffold not started |
| P1 | Black-Scholes and Greeks | 1 | Planned |
| — | Collector skeleton (after P1) | 1 | Planned |
| P2 | Implied volatility (+ SPY American-exercise lesson) | 1 | Planned |
| P3 | Monte Carlo | 1 | Planned |
| P4 | Heston (Fourier and QE) | 1 | Planned |
| P5 | Data pipeline (hardened) | 2 | Outlined |
| P6 | Calibration | 2 | Outlined |
| P7 | Vol surface and arbitrage | 2 | Outlined |
| P8 | Neural surrogate | 3 | Outlined |
| P9 | Deep hedging | 3 | Outlined |
| P10 | Risk engine | 4 | Outlined |
| P11 | Service layer and UI | 4 | Outlined |
| P12 | Risk copilot (MCP) | 5 | Outlined |
| P13 | SFT+DPO fine-tuned copilot (Colab) | 5 | Outlined |
| P14 | Stretch: simulation-based inference | 6 | Optional |

Only Part 1 has a detailed plan. Each later part's plan is written when the previous part ends.

## 6. Where we are right now

**Done:**
- Design document written, reviewed by a fresh builder-check subagent, updated, and **approved by
  Krishna**
- Roadmap and Part 1 implementation plan written
- **Lesson 0 (maths toolkit) written and delivered.** Every code snippet and worked example in it
  was executed and the numbers match. It covers expectation and variance, Jensen's inequality,
  the normal distribution, log returns, compounding and discounting, forwards and dividend yield,
  the lognormal and the `-sigma^2/2` term, the square-root-of-time rule, Brownian motion and GBM,
  a seven-line Monte Carlo preview, eight exercises with answers, and a seven-question ready check.

**Not done:**
- Krishna has **not yet responded** to the Lesson 0 ready check
- Task 1 (project scaffold: `pyproject.toml`, venv, tests, CI workflow, ADR-0001, `CLAUDE.md` and
  the other doc files) has **not started**. No product code exists.
- **Nothing is committed.** The whole `options-vol-platform/` folder is untracked.
- The repo's working tree has many unrelated uncommitted changes from other projects. When
  committing, stage only `options-vol-platform/` and `.github/workflows/options-vol-platform-tests.yml`,
  **never `git add -A`**, and only when Krishna asks.

**Next steps, in order:**
1. Krishna does Lesson 0's ready check (section 12 of the lesson); close any gaps
2. Task 1: scaffold, written as the failing smoke test first, then the package, then CI
3. Lesson 1 (Black-Scholes and Greeks), then Task 2

## 7. Files that exist

```
options-vol-platform/
  HANDOFF.md                                                (this file)
  lessons/00-setup-and-maths-refresher.md
  docs/superpowers/specs/2026-10-24-options-vol-platform-design.md   (approved design)
  docs/superpowers/plans/2026-10-24-roadmap.md                       (six parts, engagement stages)
  docs/superpowers/plans/2026-10-24-part1-quant-core.md              (6 detailed tasks)
```

Not yet created: `product/`, `engagement/`, `CLAUDE.md`, `PLAN.md`, `ARCHITECTURE.md`,
`DECISIONS.md`, `README.md`, ADRs, and `.github/workflows/options-vol-platform-tests.yml`.

## 8. Conventions to follow

- Match sibling projects in the repo (`llm-router`, `llm-gateway-slo`): `CLAUDE.md`, `PLAN.md`,
  `ARCHITECTURE.md`, `DECISIONS.md` with ADRs under `docs/decisions/`, `pyproject.toml`, `src/`,
  `tests/`
- Python 3.11, ruff (line length 100, rules E/F/I/UP/B/SIM), pytest
- Market data lives **outside the repo** at `VOLPLATFORM_DATA_DIR` (default `D:\options-vol-data`);
  datasets and models go on D:, not C:
- Vega and rho reported per 1.00 change, theta per year; all rates continuously compounded
- Existing workflow to model CI on: `.github/workflows/causal-engine-tests.yml` (path-filtered,
  `working-directory`, Python 3.11)
- Do not reveal or write down the client event script or the client data's messiness

## 9. How to resume in a new chat

Say something like:

> "I'm continuing the Options Vol Platform project. Read
> `D:\GenAI_udemy\Git_Projects\options-vol-platform\HANDOFF.md`, the approved design in
> `docs\superpowers\specs\`, and the Part 1 plan in `docs\superpowers\plans\`. The original session
> ID is `aee6cf73-114b-4b23-89e1-72a5118dae5b`. I've finished Lesson 0; here are my ready-check
> answers: ..."

The new session should follow the teach-first method (lesson, ready check, build, verify,
checkpoint), deliver lesson content in full at once, and not start Task 1 until the Lesson 0 ready
check is done.
