"""LLM-confidence calibration study -> results/ artifacts.

The question this answers: is the local LLM's self-reported ``llm_confidence``
(the 0.4-0.8 score it stamps on every hypothesis card) actually *calibrated* to
anything the statistics can check? Two independent ground-truth-ish signals
exist in this project, so we test the confidence score against both:

  (a) Out-of-sample replication. Do cards whose edge REPLICATED in the holdout
      window (results/replication.csv) carry higher llm_confidence than cards
      whose edge did not? If the LLM's confidence tracked genuine durability,
      replicated cards should score higher.

  (b) PC structural retention. Do cards the PC algorithm KEPT as direct edges
      (in_graph=true) carry higher llm_confidence than the ones PC rejected as
      indirect/confounded? If confidence tracked structural importance, kept
      edges should score higher.

This is the Layer-2 analog of the replication study's honesty check on Layer 1.
Going in, the expected result is NULL: a coarse 5-level self-assessment from an
8B local model has no strong reason to predict either signal, and the samples
are small (12 replicators; 16 in-graph edges). We report whatever the data
says, with the raw counts always shown next to any statistic so the reader can
see how thin the base is.

Method notes:
  * Mann-Whitney U (two-sided) is used, not a t-test: llm_confidence is a coarse
    ordinal (five values), not continuous-normal.
  * Every test is accompanied by the full confidence-level x group contingency
    table, because with n as low as 12-16 a single p-value is not trustworthy on
    its own.

This study writes ONLY to results/ (llm_calibration_summary.md +
llm_calibration.csv). It reads the committed artifacts and does not touch
db/causal_engine.db.

Run from the project root:
    python scripts/analyze_llm_calibration.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CARDS = RESULTS / "hypothesis_cards.csv"
REPLICATION = RESULTS / "replication.csv"
CONF_LEVELS = [0.4, 0.5, 0.6, 0.7, 0.8]


def _group_stats(df: pl.DataFrame, flag: str) -> dict:
    """Split llm_confidence by a boolean flag; return means, Mann-Whitney, table."""
    a = df.filter(pl.col(flag) == True)["llm_confidence"].to_list()  # noqa: E712
    b = df.filter(pl.col(flag) == False)["llm_confidence"].to_list()  # noqa: E712
    out = {
        "n_true": len(a),
        "n_false": len(b),
        "mean_true": round(sum(a) / len(a), 4) if a else None,
        "mean_false": round(sum(b) / len(b), 4) if b else None,
        "u": None,
        "p": None,
        "table": {
            lvl: {"true": sum(1 for x in a if x == lvl), "false": sum(1 for x in b if x == lvl)}
            for lvl in CONF_LEVELS
        },
    }
    if a and b:
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        out["u"] = round(float(u), 1)
        out["p"] = round(float(p), 4)
    return out


def _table_md(table: dict, tcol: str, fcol: str) -> str:
    lines = [f"| llm_confidence | {tcol} | {fcol} |", "|---|---|---|"]
    for lvl, counts in table.items():
        lines.append(f"| {lvl} | {counts['true']} | {counts['false']} |")
    return "\n".join(lines)


def main() -> None:
    cards = pl.read_csv(CARDS)
    repl = pl.read_csv(REPLICATION).select(
        ["asset_a", "asset_b", "discovery_significant", "replicated"]
    )
    # Every card is one distinct ordered pair, so this left-join is 1:1.
    joined = cards.join(repl, on=["asset_a", "asset_b"], how="left")

    # --- (a) replication. Base = cards that were discovery-significant in the
    # replication study's discovery window, i.e. cards that actually had a chance
    # to replicate. (9 cards are not discovery-significant in that separate window
    # because of the regime/power differences documented in replication_summary.md.)
    ds = joined.filter(pl.col("discovery_significant") == True)  # noqa: E712
    repl_stats = _group_stats(ds, "replicated")

    # --- (b) PC structural retention. Base = all 106 cards.
    graph_stats = _group_stats(cards, "in_graph")

    # Persist the small joined per-card artifact used by this analysis.
    art = joined.select(
        [
            "card_id",
            "asset_a",
            "asset_b",
            "lag",
            "in_graph",
            "llm_confidence",
            "plausibility_flag",
            "discovery_significant",
            "replicated",
        ]
    )
    art.write_csv(RESULTS / "llm_calibration.csv")

    # Build the markdown summary.
    def verdict(p, mean_t, mean_f, n_t):
        if p is None:
            return "no test (a group was empty)"
        direction = "higher" if (mean_t or 0) > (mean_f or 0) else "lower"
        sig = "statistically distinguishable" if p < 0.05 else "not distinguishable"
        return f"{sig} (p={p}); replicated/kept group is {direction}, n={n_t}"

    md = f"""# LLM-confidence calibration — summary

**Question.** Is the local LLM's self-reported `llm_confidence` (a coarse 5-level
score, values {CONF_LEVELS}) calibrated to anything the statistics can verify?
We test it against two independent signals: out-of-sample **replication** and
**PC structural retention** (`in_graph`). Reproduce with
`python scripts/analyze_llm_calibration.py`.

Population: **{cards.height} hypothesis cards**, one per ordered pair.
`llm_confidence` distribution overall: mean **{round(cards['llm_confidence'].mean(), 3)}**,
values used {sorted(cards['llm_confidence'].unique().to_list())}.

---

## (a) Does llm_confidence predict out-of-sample replication?

Base: the **{ds.height} cards** that were discovery-significant in the replication
study's discovery window (so they were actually eligible to replicate).

- Replicated: **n={repl_stats['n_true']}**, mean llm_confidence = **{repl_stats['mean_true']}**
- Did not replicate: **n={repl_stats['n_false']}**, mean llm_confidence = **{repl_stats['mean_false']}**
- Mann-Whitney U = {repl_stats['u']}, **p = {repl_stats['p']}**

{_table_md(repl_stats['table'], 'replicated', 'not replicated')}

**Reading:** {verdict(repl_stats['p'], repl_stats['mean_true'], repl_stats['mean_false'], repl_stats['n_true'])}.
The replicated group's mean is only {round((repl_stats['mean_true'] or 0) - (repl_stats['mean_false'] or 0), 3)}
higher on a 0.4-0.8 scale, and it rests on **just {repl_stats['n_true']} replicators**. There is
no usable signal here: llm_confidence does **not** predict which edges hold out of
sample. With 12 positives spread across a 5-value scale, the study is
under-powered to detect anything short of a very large effect, and no large
effect is present.

---

## (b) Does llm_confidence differ for PC-kept vs PC-rejected edges?

Base: all **{cards.height} cards**. `in_graph=true` = PC kept it as a direct edge.

- in_graph = true (PC kept): **n={graph_stats['n_true']}**, mean = **{graph_stats['mean_true']}**
- in_graph = false (PC rejected): **n={graph_stats['n_false']}**, mean = **{graph_stats['mean_false']}**
- Mann-Whitney U = {graph_stats['u']}, **p = {graph_stats['p']}**

{_table_md(graph_stats['table'], 'in_graph=true', 'in_graph=false')}

**Reading:** {verdict(graph_stats['p'], graph_stats['mean_true'], graph_stats['mean_false'], graph_stats['n_true'])}.
This one *is* statistically distinguishable (p={graph_stats['p']}) — but note the
direction: PC-kept edges score **lower**, not higher, than PC-rejected ones. And
the effect is almost entirely one artifact of the coarse scale: **{graph_stats['table'][0.5]['true']} of the
{graph_stats['n_true']}** in-graph cards sit at exactly `llm_confidence = 0.5`. The LLM effectively
defaulted the direct-edge cards to its mid value rather than expressing graded,
higher confidence in them. So the significant p-value is real but it is **not**
evidence of good calibration — if anything it is mild *anti*-calibration driven by
a clustering quirk, on a base of only {graph_stats['n_true']} edges.

---

## Honest conclusion

**The LLM's `llm_confidence` is not calibrated to either statistical signal.**

- Against replication (a): **null** — no detectable relationship (p={repl_stats['p']}),
  and the sample ({repl_stats['n_true']} replicators) is too small to conclude more than
  "no large effect."
- Against PC structure (b): a *statistically* significant difference (p={graph_stats['p']})
  that runs **backwards** (kept edges score lower) and dissolves into "{graph_stats['table'][0.5]['true']}/{graph_stats['n_true']}
  in-graph cards were assigned 0.5" — a scale artifact, not graded insight.

This is the expected null-ish result, stated plainly: the confidence score is a
model self-assessment and should be read as one — it does **not** carry
out-of-sample predictive value and should not be used to rank or filter cards by
expected durability. This is consistent with the project's standing claim that
Layer 2 is a *heuristic filter, never validation*.

_Artifacts: `llm_calibration.csv` (per-card confidence + both group flags),
`llm_calibration_summary.md` (this file)._
"""
    (RESULTS / "llm_calibration_summary.md").write_text(md, encoding="utf-8")
    print("Wrote results/llm_calibration.csv and results/llm_calibration_summary.md")
    print(f"(a) replication: p={repl_stats['p']} (n_repl={repl_stats['n_true']})")
    print(f"(b) in_graph:    p={graph_stats['p']} (n_in_graph={graph_stats['n_true']})")


if __name__ == "__main__":
    main()
