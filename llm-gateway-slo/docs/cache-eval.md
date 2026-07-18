# Cache eval — semantic-cache threshold (v0.3)

**Why this exists:** a wrong cache hit is worse than a slow answer, so the semantic-cache
similarity threshold is chosen from labeled data, not guessed. Regenerate with
`python eval/run_cache_eval.py`.

## Setup

- Embedder: `sentence-transformers` (`all-MiniLM-L6-v2`), cosine over L2-normalized vectors.
- Dataset: `eval/data/cache_pairs.jsonl` — 116 pairs (54 should-hit, 62 must-not-hit).
- Constraint: **false-hit rate < 1%** of must-not-hit pairs.

## Headline finding

Embedding cosine **alone cannot** meet the false-hit budget on this data. A small, identifiable class of pairs — **polarity flips** (enable/disable, scale up/down) and **argument swaps** (`convert 10 km to miles` vs `10 miles to km`) — scores *higher* than genuine paraphrases (0.98+ vs a 0.976 best-paraphrase). No threshold separates them.

So the cache pairs a high-recall cosine threshold with a cheap lexical **guard** that rejects exactly that class (`gateway/cache/guards.py`). The guard is what makes the false-hit budget reachable.

## Chosen operating point (cosine + guard)

- **Threshold = 0.90** with the lexical guard **on**.
- Recall = **59.3%** (32/54 should-hit served)
- False-hit rate = **0.0%** (0/62 must-not-hit)
- Precision = 100.0%

At the same threshold **without** the guard: recall 59.3%, false-hit **24.2%** (15 false hits). The guard removes 15 false hit(s) here.

## Threshold sweep

Recall / false-hit rate at each threshold, guard off vs on:

| Threshold | Recall (no guard) | False-hit (no guard) | Recall (guard) | False-hit (guard) |
|---|---|---|---|---|
| 0.70 | 100.0% | 48.4% | 100.0% | 8.1% |
| 0.72 | 100.0% | 45.2% | 100.0% | 6.5% |
| 0.74 | 100.0% | 41.9% | 100.0% | 6.5% |
| 0.76 | 100.0% | 40.3% | 100.0% | 4.8% |
| 0.78 | 100.0% | 38.7% | 100.0% | 3.2% |
| 0.80 | 98.1% | 37.1% | 98.1% | 1.6% |
| 0.82 | 92.6% | 33.9% | 92.6% | 1.6% |
| 0.84 | 90.7% | 29.0% | 90.7% | 1.6% |
| 0.86 | 85.2% | 29.0% | 85.2% | 1.6% |
| 0.88 | 74.1% | 27.4% | 74.1% | 1.6% |
| 0.90 | 59.3% | 24.2% | 59.3% | 0.0%  ← chosen |
| 0.92 | 42.6% | 22.6% | 42.6% | 0.0% |
| 0.94 | 25.9% | 17.7% | 25.9% | 0.0% |
| 0.96 | 14.8% | 12.9% | 14.8% | 0.0% |
| 0.98 | 0.0% | 6.5% | 0.0% | 0.0% |

## Failure cases (the honest part)

**Hardest negatives** — must-not-hit pairs with the highest cosine. `guard` shows whether the lexical guard catches it; these are exactly the pairs cosine cannot separate:

| cosine | guard catches? | prompt A | prompt B |
|---|---|---|---|
| 0.988 | yes | what is in shipment TRK9981 | what is in shipment TRK9982 |
| 0.987 | yes | convert 10 km to miles | convert 10 miles to km |
| 0.982 | yes | show details for invoice 20455 | show details for invoice 20456 |
| 0.981 | yes | what happened in build 4471 | what happened in build 4472 |
| 0.980 | yes | summarize order 8891 | summarize order 8892 |
| 0.978 | yes | how do I scale up a deployment in kubernetes | how do I scale down a deployment in kubernetes |

**Recall cost of the guard:** 0 should-hit pair(s) also trip the guard and are (conservatively) not served from cache:
- None — the guard did not reject any genuine paraphrase in this set.

**Genuine repeats missed at threshold 0.90** (22 of 54) — the deliberate price of a near-zero false-hit rate, ranked by how far below the line they fell:

| cosine | prompt A | prompt B |
|---|---|---|
| 0.797 | what is the chemical symbol for gold | which symbol represents gold on the periodic table |
| 0.812 | what is the speed of light | how fast does light travel |
| 0.813 | what is the boiling point of water | at what temperature does water boil |
| 0.817 | summarize order 8891 | give me a summary of order 8891 |
| 0.836 | what are the symptoms of the flu | what signs indicate that someone has the flu |
| 0.843 | explain the theory of relativity | can you describe einstein's theory of relativity |
| 0.854 | explain how photosynthesis works | can you describe the process of photosynthesis |
| 0.858 | translate hello into french | what is the french word for hello |
| 0.867 | what is machine learning | can you explain what machine learning means |
| 0.873 | what is inflation in economics | can you explain what economic inflation is |
| 0.874 | how do I create a virtual environment in python | steps to set up a python virtual environment |
| 0.876 | how do I take a screenshot on a mac | what's the way to capture a screenshot on macos |

## Limitations

- Hand-curated, English-only, single-turn prompts; numbers are only as representative as the set. It is meant to *grow* — real missed/false hits from production traces become new labeled rows and re-tune the threshold.
- The guard is a lexical heuristic, not a learned model: it catches the antonym/swap class by construction and will miss other confusable classes a cross-encoder re-ranker would. That is the next lever if the trace-fed dataset shows new false-hit classes.
- Threshold and guard are embedder-specific: changing the embedding model re-runs this.
