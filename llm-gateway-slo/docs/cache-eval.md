# Cache eval — semantic-cache threshold (v0.3)

**Why this exists:** a wrong cache hit is worse than a slow answer, so the semantic-cache
similarity threshold is chosen from labeled data, not guessed. Regenerate with
`python eval/run_cache_eval.py`.

## Setup

- Embedder: `sentence-transformers` (`all-MiniLM-L6-v2`), cosine over L2-normalized vectors.
- Dataset: `eval/data/cache_pairs.jsonl` — 100 pairs (50 should-hit, 50 must-not-hit).
- Constraint: **false-hit rate < 1%** of must-not-hit pairs.

## Headline finding

Embedding cosine **alone cannot** meet the false-hit budget on this data. A small, identifiable class of pairs — **polarity flips** (enable/disable, scale up/down) and **argument swaps** (`convert 10 km to miles` vs `10 miles to km`) — scores *higher* than genuine paraphrases (0.98+ vs a 0.976 best-paraphrase). No threshold separates them.

So the cache pairs a high-recall cosine threshold with a cheap lexical **guard** that rejects exactly that class (`gateway/cache/guards.py`). The guard is what makes the false-hit budget reachable.

## Chosen operating point (cosine + guard)

- **Threshold = 0.90** with the lexical guard **on**.
- Recall = **58.0%** (29/50 should-hit served)
- False-hit rate = **0.0%** (0/50 must-not-hit)
- Precision = 100.0%

At the same threshold **without** the guard: recall 58.0%, false-hit **10.0%** (5 false hits). The guard removes 5 false hit(s) here.

## Threshold sweep

Recall / false-hit rate at each threshold, guard off vs on:

| Threshold | Recall (no guard) | False-hit (no guard) | Recall (guard) | False-hit (guard) |
|---|---|---|---|---|
| 0.70 | 100.0% | 38.0% | 100.0% | 10.0% |
| 0.72 | 100.0% | 34.0% | 100.0% | 8.0% |
| 0.74 | 100.0% | 30.0% | 100.0% | 8.0% |
| 0.76 | 100.0% | 28.0% | 100.0% | 6.0% |
| 0.78 | 100.0% | 26.0% | 100.0% | 4.0% |
| 0.80 | 98.0% | 24.0% | 98.0% | 2.0% |
| 0.82 | 94.0% | 20.0% | 94.0% | 2.0% |
| 0.84 | 92.0% | 14.0% | 92.0% | 2.0% |
| 0.86 | 86.0% | 14.0% | 86.0% | 2.0% |
| 0.88 | 74.0% | 14.0% | 74.0% | 2.0% |
| 0.90 | 58.0% | 10.0% | 58.0% | 0.0%  ← chosen |
| 0.92 | 40.0% | 8.0% | 40.0% | 0.0% |
| 0.94 | 26.0% | 4.0% | 26.0% | 0.0% |
| 0.96 | 16.0% | 4.0% | 16.0% | 0.0% |
| 0.98 | 0.0% | 2.0% | 0.0% | 0.0% |

## Failure cases (the honest part)

**Hardest negatives** — must-not-hit pairs with the highest cosine. `guard` shows whether the lexical guard catches it; these are exactly the pairs cosine cannot separate:

| cosine | guard catches? | prompt A | prompt B |
|---|---|---|---|
| 0.987 | yes | convert 10 km to miles | convert 10 miles to km |
| 0.978 | yes | how do I scale up a deployment in kubernetes | how do I scale down a deployment in kubernetes |
| 0.936 | yes | how to increase font size in vscode | how to decrease font size in vscode |
| 0.924 | yes | how do I enable dark mode | how do I disable dark mode |
| 0.911 | yes | what year did world war 1 start | what year did world war 1 end |
| 0.887 | NO | what is the freezing point of water in celsius | what is the freezing point of water in fahrenheit |

**Recall cost of the guard:** 0 should-hit pair(s) also trip the guard and are (conservatively) not served from cache:
- None — the guard did not reject any genuine paraphrase in this set.

**Genuine repeats missed at threshold 0.90** (21 of 50) — the deliberate price of a near-zero false-hit rate, ranked by how far below the line they fell:

| cosine | prompt A | prompt B |
|---|---|---|
| 0.797 | what is the chemical symbol for gold | which symbol represents gold on the periodic table |
| 0.812 | what is the speed of light | how fast does light travel |
| 0.813 | what is the boiling point of water | at what temperature does water boil |
| 0.836 | what are the symptoms of the flu | what signs indicate that someone has the flu |
| 0.843 | explain the theory of relativity | can you describe einstein's theory of relativity |
| 0.854 | explain how photosynthesis works | can you describe the process of photosynthesis |
| 0.858 | translate hello into french | what is the french word for hello |
| 0.867 | what is machine learning | can you explain what machine learning means |
| 0.873 | what is inflation in economics | can you explain what economic inflation is |
| 0.874 | how do I create a virtual environment in python | steps to set up a python virtual environment |
| 0.876 | how do I take a screenshot on a mac | what's the way to capture a screenshot on macos |
| 0.878 | what year did world war 2 end | in which year did the second world war end |

## Limitations

- Hand-curated, English-only, single-turn prompts; numbers are only as representative as the set. It is meant to *grow* — real missed/false hits from production traces become new labeled rows and re-tune the threshold.
- The guard is a lexical heuristic, not a learned model: it catches the antonym/swap class by construction and will miss other confusable classes a cross-encoder re-ranker would. That is the next lever if the trace-fed dataset shows new false-hit classes.
- Threshold and guard are embedder-specific: changing the embedding model re-runs this.
