# LLM-confidence calibration — summary

**Question.** Is the local LLM's self-reported `llm_confidence` (a coarse 5-level
score, values [0.4, 0.5, 0.6, 0.7, 0.8]) calibrated to anything the statistics can verify?
We test it against two independent signals: out-of-sample **replication** and
**PC structural retention** (`in_graph`). Reproduce with
`python scripts/analyze_llm_calibration.py`.

Population: **106 hypothesis cards**, one per ordered pair.
`llm_confidence` distribution overall: mean **0.568**,
values used [0.4, 0.5, 0.6, 0.7, 0.8].

---

## (a) Does llm_confidence predict out-of-sample replication?

Base: the **97 cards** that were discovery-significant in the replication
study's discovery window (so they were actually eligible to replicate).

- Replicated: **n=12**, mean llm_confidence = **0.6**
- Did not replicate: **n=85**, mean llm_confidence = **0.5588**
- Mann-Whitney U = 618.0, **p = 0.196**

| llm_confidence | replicated | not replicated |
|---|---|---|
| 0.4 | 0 | 1 |
| 0.5 | 5 | 45 |
| 0.6 | 3 | 27 |
| 0.7 | 3 | 12 |
| 0.8 | 1 | 0 |

**Reading:** not distinguishable (p=0.196); replicated/kept group is higher, n=12.
The replicated group's mean is only 0.041
higher on a 0.4-0.8 scale, and it rests on **just 12 replicators**. There is
no usable signal here: llm_confidence does **not** predict which edges hold out of
sample. With 12 positives spread across a 5-value scale, the study is
under-powered to detect anything short of a very large effect, and no large
effect is present.

---

## (b) Does llm_confidence differ for PC-kept vs PC-rejected edges?

Base: all **106 cards**. `in_graph=true` = PC kept it as a direct edge.

- in_graph = true (PC kept): **n=16**, mean = **0.5188**
- in_graph = false (PC rejected): **n=90**, mean = **0.5767**
- Mann-Whitney U = 422.5, **p = 0.0045**

| llm_confidence | in_graph=true | in_graph=false |
|---|---|---|
| 0.4 | 0 | 2 |
| 0.5 | 14 | 37 |
| 0.6 | 1 | 33 |
| 0.7 | 1 | 16 |
| 0.8 | 0 | 2 |

**Reading:** statistically distinguishable (p=0.0045); replicated/kept group is lower, n=16.
This one *is* statistically distinguishable (p=0.0045) — but note the
direction: PC-kept edges score **lower**, not higher, than PC-rejected ones. And
the effect is almost entirely one artifact of the coarse scale: **14 of the
16** in-graph cards sit at exactly `llm_confidence = 0.5`. The LLM effectively
defaulted the direct-edge cards to its mid value rather than expressing graded,
higher confidence in them. So the significant p-value is real but it is **not**
evidence of good calibration — if anything it is mild *anti*-calibration driven by
a clustering quirk, on a base of only 16 edges.

---

## Honest conclusion

**The LLM's `llm_confidence` is not calibrated to either statistical signal.**

- Against replication (a): **null** — no detectable relationship (p=0.196),
  and the sample (12 replicators) is too small to conclude more than
  "no large effect."
- Against PC structure (b): a *statistically* significant difference (p=0.0045)
  that runs **backwards** (kept edges score lower) and dissolves into "14/16
  in-graph cards were assigned 0.5" — a scale artifact, not graded insight.

This is the expected null-ish result, stated plainly: the confidence score is a
model self-assessment and should be read as one — it does **not** carry
out-of-sample predictive value and should not be used to rank or filter cards by
expected durability. This is consistent with the project's standing claim that
Layer 2 is a *heuristic filter, never validation*.

_Artifacts: `llm_calibration.csv` (per-card confidence + both group flags),
`llm_calibration_summary.md` (this file)._
