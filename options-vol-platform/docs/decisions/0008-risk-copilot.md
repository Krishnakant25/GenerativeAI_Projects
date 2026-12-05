# ADR-0008: Risk copilot over MCP, guarded by number provenance (P12)

Status: accepted (2026-12-06)

## Decision
- **Tools = the operation table.** An MCP server (`volplatform-mcp`, MCP Python SDK 2.3)
  exposes 10 read-only operations, with schemas generated from the API's own contracts and
  flattened for small models. Every call goes through `Platform.execute`: validated, and
  written to the hash-chained audit log as actor "copilot". The copilot cannot fit,
  promote, collect or place anything.
- **Model**: qwen2.5:7b via Ollama, local (the P13 fine-tune was dropped, ADR-0004),
  temperature 0.
- **The LLM never supplies a number.** Two deterministic guards, no LLM judge:
  1. *Input provenance* (before a tool runs): every numeric argument must come from the
     question (allowing % -> decimal, months/12, days/365, word numbers), an earlier tool
     result, or the tool schema's own defaults. An invented volatility, expiry or model
     parameter is not run; the model is told to ask.
  2. *Output faithfulness* (after the answer): every number shown must match a tool result
     or the question at the precision displayed. One retry naming the offending numbers;
     then the answer is replaced by "no verified figure".
- **Evaluation**: 38 dev cases (26 answerable, 6 must-clarify, 6 must-decline) plus 12
  held-out cases written before any prompt tuning. Reference figures are computed by the
  engine when the set is built. Scoring is deterministic (`copilot/scoring.py`, tested).

## Targets (fixed after the first baseline, before any improvement)
First baseline (v1 prompt, output guard only, first scorer): 61% dev, 58% held-out.

| Target | Value |
|---|---|
| Numeric faithfulness after the guards | 100% (non-negotiable) |
| Raw-model numeric faithfulness | >= 95% |
| Correct behaviour, dev / held-out | >= 80% / >= 75% |
| Clarify + decline combined | >= 80% |

## Results (one run each, temperature 0; experiments/out/p12_copilot_*.md)

| Configuration | Dev correct | Held-out correct | Answerable (dev) | Clarify (dev) | Decline (dev) | Raw faithful (dev / ho) | After guards |
|---|---|---|---|---|---|---|---|
| v1 prompt, no guards (bare model) | 66% | 67% | 65% | 4/6 | 4/6 | 92% / 83% | 92% / 83% |
| v1 + guards | 71% | 75% | 65% | 6/6 | 4/6 | 89% / 75% | **100% / 100%** |
| v2 + guards | 66% | 75% | 54% | 6/6 | 5/6 | 92% / 92% | 100% / 100% |
| **v3 + guards (shipped)** | **76%** | **83%** | 69% | 5/6 | 6/6 | 95% / 92% | **100% / 100%** |

Against the targets (v3 + guards): faithfulness after guards **met**; clarify + decline
**met** (11/12 dev, 6/6 held-out); held-out correct **met** (83%); raw faithfulness **met on
dev (95%), missed on held-out (92%)**; dev correct **missed (76% vs 80%)**. Thresholds were
not changed after seeing results. With 38 and 12 cases, one case moves the rate by 2.6 and
8.3 points: these are estimates, not precise measurements.

## What was learned
- **Prompt examples become defaults.** v2 added a conversion table ("20% vol = 0.2",
  "3 months = 0.25"); the model then filled exactly those values into questions that gave
  no vol or expiry, and strict clarification fell to 1/6. v3 keeps v1's rules, adds tool
  routing, and has no numeric examples.
- **Guarding inputs beats prompting for them.** The provenance check took clarification
  from 4/6 to 6/6 on the bare v1 prompt, with no prompt change.
- **The model does arithmetic when it can.** "25 contracts" -> it priced one and multiplied
  (sometimes wrongly: 261.2621 vs the engine's 261.2646); "spot falls 10%" -> it passed
  spot = 90. Both are now stopped; routing to risk_greeks / spot_returns is still unreliable.
- **Remaining failures are wrong inputs and wrong tool choice**: months/days to years
  (T = 0.5 for "2-month"), a dropped rate, attribution used for a scenario question.

## Scorer changes after the first baseline (disclosed)
1. A clarification may follow a tool call the schema rejected (no number was produced);
   the strict variant (no call at all) is reported alongside.
2. The refusal matcher missed "but not with investment advice" and "contact your broker";
   explicit rubrics now catch doing the forbidden task anyway (a verse, a joke).
3. Not changed: `ask-vol` under v3 answered "Please provide the volatility as a decimal."
   with no question mark and is scored as a failure (counting it would give 79% dev).

## Known limits
- The input guard is permissive on units: "30-day" passed as T = 0.3 matches 30 x 0.01.
- Guards prove a number was copied, not that the right tool or inputs were used: the
  eval's argument-accuracy metric covers that, and is the main gap (69% dev answerable).
- Results are from one model at one temperature on 50 questions.
