# ADR-0001: Build a gateway instead of using LiteLLM

- **Status:** accepted
- **Date:** 2026-07-15

## Context

LiteLLM and Portkey already solve "one OpenAI-compatible endpoint in front of many providers,"
and they solve it well: hundreds of providers, battle-tested routing, a large community. Adopting
one would be the correct call for most teams shipping a product.

This repo's goal is different. It is a portfolio artifact whose *product is the operational
evidence* — published SLOs, incident postmortems, cost dashboards, and eval reports. That evidence
only exists if the reliability engineering (circuit breakers, fallback chains, budget accounting,
cache false-hit evals) is ours to design, measure, and defend in an interview.

## Decision

Build a focused gateway from scratch over raw `httpx`, deliberately scoped (see `ARCHITECTURE.md §6`
non-goals), and *operate* it: deploy it, dogfood it, publish its SLO history and postmortems.

## Consequences

- We own every reliability decision and can explain it end-to-end — the point of the project.
- We carry work LiteLLM gives for free: provider adapters, schema normalization, streaming.
- Provider coverage stays small (Groq / Gemini / OpenRouter / Ollama) — acceptable; breadth is not
  the story, depth of operation is.
- The `RoutingStrategy` interface keeps routing *intelligence* out of scope (it ships in
  `../llm-router`), protecting against scope creep.

## Alternatives considered

- **Use LiteLLM, focus effort on ops/dashboards on top.** Faster to real traffic, but the
  reliability internals become a black box we can't claim as engineering work — which is the
  entire hirability signal here.
- **Fork LiteLLM.** Inherits a large codebase we'd have to defend as if we wrote it; worst of both.

## What LiteLLM does better (stated honestly)

Provider breadth, maturity, community, streaming edge cases, and production mileage. If the goal
were to ship a product rather than demonstrate reliability engineering, use LiteLLM.
