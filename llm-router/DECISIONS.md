# Open decisions — LLM Router (owner: Krishna)

Defaults let work start; override any. Each decision becomes an ADR once made.

## D1 — Project name
- Ideas: `tierline`, `routeworthy`, `modelrouter`, plain `llm-router`.
- **Default:** `llm-router`.

## D2 — Packaging relative to the gateway
- **(a) Separate repo, installed into the gateway as a plugin package** — two resume entries, two
  README stories, clean interface pressure. *(default)*
- (b) Module inside the gateway repo — simpler ops, but the router's story gets buried.

## D3 — Difficulty taxonomy
- **(a) 4 classes: trivial / standard / complex / reasoning** — maps 1:1 to the 4-tier ladder. *(default)*
- (b) 3 classes — easier to classify accurately, coarser savings.
- (c) Regression (continuous difficulty score) — elegant, harder to label and explain.

## D4 — Tier ladder (initial models)
- **(a) ollama llama3.2:3b → groq llama-3.3-70b → gemini-2.5-flash → gemini-2.5-pro** *(default)*
- (b) Insert OpenRouter free models as a tier — more ladder resolution, more quota juggling.
- Revisit whenever providers change — that's a policy-version bump, which the system is built for.

## D5 — Judge model & calibration bar
- **(a) Gemini 2.5 Flash judge, ship only if ≥85% agreement with your 100 hand labels** *(default)*
- (b) Two-judge ensemble (Gemini + Groq Llama 70B), disagreements → human queue — stronger, slower.

## D6 — Classifier v3 (distilled cross-encoder)
- (a) Committed stretch goal.
- **(b) Only if v2's error analysis shows a ceiling that more/better data can't fix** — decide on
  evidence, document either way. *(default)*

## D7 — Shadow sampling rate on live traffic
- **(a) 20% sampled, capped by a daily shadow-token budget enforced via the gateway** — protects
  free-tier quota. *(default)*
- (b) 100% mirroring — faster statistics, burns quota; viable only during low-traffic weeks.

## D8 — Low-confidence policy
- **(a) Escalate one tier when classifier confidence < threshold (tuned on benchmark)** *(default)*
- (b) Escalate to top tier — safest, most expensive; benchmark both, publish the cost delta.

## D9 — Conversation stickiness
- **(a) Route once per conversation (first user turn decides tier)** — simple, predictable. *(default)*
- (b) Re-route per turn with hysteresis — more savings on long chats, more complexity; candidate
  for a later policy version rather than v1.
