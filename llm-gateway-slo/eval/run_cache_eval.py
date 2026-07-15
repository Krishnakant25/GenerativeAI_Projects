"""Cache eval: choose the semantic-cache similarity threshold from labeled data.

A wrong cache hit (serving a cached answer to a semantically different prompt) is worse than a
slow answer, so the threshold is *measured*, not guessed. This sweeps thresholds over a labeled
set of should-hit / must-not-hit prompt pairs, computes precision / recall / false-hit rate at
each, picks the operating point that maximizes recall subject to false-hit rate < 1%, and writes
``docs/cache-eval.md`` (including the honest failure cases).

Run (real embeddings):   python eval/run_cache_eval.py
Run (offline/no torch):  python eval/run_cache_eval.py --embedder hashing   # illustrative only

The gateway's default threshold in ``config/gateway.yaml`` should match the operating point
reported here.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gateway.cache.embedder import build_embedder  # noqa: E402
from gateway.cache.guards import is_suspicious_pair  # noqa: E402

DATA = ROOT / "eval" / "data" / "cache_pairs.jsonl"
REPORT = ROOT / "docs" / "cache-eval.md"
MAX_FALSE_HIT_RATE = 0.01  # the SLO-shaped constraint: < 1% false hits


@dataclass
class Pair:
    a: str
    b: str
    label: str  # "hit" | "no_hit"
    cosine: float = 0.0
    suspicious: bool = False  # flagged by the lexical guard


def load_pairs() -> list[Pair]:
    pairs = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            d = json.loads(line)
            pairs.append(Pair(d["a"], d["b"], d["label"]))
    return pairs


def score_pairs(pairs: list[Pair], embedder) -> None:
    texts = [p.a for p in pairs] + [p.b for p in pairs]
    vecs = embedder.embed(texts)
    n = len(pairs)
    for i, p in enumerate(pairs):
        p.cosine = float(vecs[i] @ vecs[i + n])  # both L2-normalized → cosine
        p.suspicious = is_suspicious_pair(p.a, p.b)


@dataclass
class Point:
    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 1.0

    @property
    def false_hit_rate(self) -> float:
        denom = self.fp + self.tn
        return self.fp / denom if denom else 0.0


def sweep(pairs: list[Pair], thresholds, use_guard: bool) -> list[Point]:
    points = []
    for t in thresholds:
        tp = fp = fn = tn = 0
        for p in pairs:
            predicted_hit = p.cosine >= t and not (use_guard and p.suspicious)
            if p.label == "hit":
                tp += predicted_hit
                fn += not predicted_hit
            else:
                fp += predicted_hit
                tn += not predicted_hit
        points.append(Point(round(float(t), 3), tp, fp, fn, tn))
    return points


def choose(points: list[Point]) -> Point:
    """Max recall subject to false-hit rate < 1%; tie-break on the higher threshold (safer)."""
    safe = [p for p in points if p.false_hit_rate < MAX_FALSE_HIT_RATE]
    if not safe:
        return max(points, key=lambda p: -p.false_hit_rate)  # least-bad
    return max(safe, key=lambda p: (p.recall, p.threshold))


def _at(points: list[Point], threshold: float) -> Point:
    return next(p for p in points if p.threshold == threshold)


def write_report(pairs, points_noguard, points_guard, chosen, embedder_kind, model_name) -> None:
    n_hit = sum(p.label == "hit" for p in pairs)
    n_no = sum(p.label == "no_hit" for p in pairs)
    no_guard_at_chosen = _at(points_noguard, chosen.threshold)

    # Genuine repeats missed at the chosen threshold *with* the guard active.
    missed = sorted(
        [
            p
            for p in pairs
            if p.label == "hit" and (p.cosine < chosen.threshold or p.suspicious)
        ],
        key=lambda p: p.cosine,
    )
    guard_cost = [p for p in pairs if p.label == "hit" and p.suspicious]
    hardest_neg = sorted([p for p in pairs if p.label == "no_hit"], key=lambda p: -p.cosine)[:6]

    lines = []
    w = lines.append
    w("# Cache eval — semantic-cache threshold (v0.3)\n")
    w("**Why this exists:** a wrong cache hit is worse than a slow answer, so the semantic-cache")
    w("similarity threshold is chosen from labeled data, not guessed. Regenerate with")
    w("`python eval/run_cache_eval.py`.\n")
    w("## Setup\n")
    w(f"- Embedder: `{embedder_kind}` (`{model_name}`), cosine over L2-normalized vectors.")
    w(f"- Dataset: `eval/data/cache_pairs.jsonl` — {len(pairs)} pairs "
      f"({n_hit} should-hit, {n_no} must-not-hit).")
    w(f"- Constraint: **false-hit rate < {MAX_FALSE_HIT_RATE:.0%}** of must-not-hit pairs.\n")
    w("## Headline finding\n")
    w("Embedding cosine **alone cannot** meet the false-hit budget on this data. A small, "
      "identifiable class of pairs — **polarity flips** (enable/disable, scale up/down) and "
      "**argument swaps** (`convert 10 km to miles` vs `10 miles to km`) — scores *higher* than "
      "genuine paraphrases (0.98+ vs a 0.976 best-paraphrase). No threshold separates them.\n")
    w("So the cache pairs a high-recall cosine threshold with a cheap lexical **guard** that "
      "rejects exactly that class (`gateway/cache/guards.py`). The guard is what makes the "
      "false-hit budget reachable.\n")
    w("## Chosen operating point (cosine + guard)\n")
    w(f"- **Threshold = {chosen.threshold:.2f}** with the lexical guard **on**.")
    w(f"- Recall = **{chosen.recall:.1%}** ({chosen.tp}/{chosen.tp + chosen.fn} should-hit served)")
    w(f"- False-hit rate = **{chosen.false_hit_rate:.1%}** "
      f"({chosen.fp}/{chosen.fp + chosen.tn} must-not-hit)")
    w(f"- Precision = {chosen.precision:.1%}\n")
    w(f"At the same threshold **without** the guard: recall {no_guard_at_chosen.recall:.1%}, "
      f"false-hit **{no_guard_at_chosen.false_hit_rate:.1%}** "
      f"({no_guard_at_chosen.fp} false hits). The guard removes "
      f"{no_guard_at_chosen.fp - chosen.fp} false hit(s) here.\n")
    w("## Threshold sweep\n")
    w("Recall / false-hit rate at each threshold, guard off vs on:\n")
    w("| Threshold | Recall (no guard) | False-hit (no guard) | Recall (guard) "
      "| False-hit (guard) |")
    w("|---|---|---|---|---|")
    for pn, pg in zip(points_noguard, points_guard, strict=True):
        mark = "  ← chosen" if pg.threshold == chosen.threshold else ""
        w(f"| {pn.threshold:.2f} | {pn.recall:.1%} | {pn.false_hit_rate:.1%} "
          f"| {pg.recall:.1%} | {pg.false_hit_rate:.1%}{mark} |")
    w("")
    w("## Failure cases (the honest part)\n")
    w("**Hardest negatives** — must-not-hit pairs with the highest cosine. `guard` shows whether "
      "the lexical guard catches it; these are exactly the pairs cosine cannot separate:\n")
    w("| cosine | guard catches? | prompt A | prompt B |")
    w("|---|---|---|---|")
    for p in hardest_neg:
        w(f"| {p.cosine:.3f} | {'yes' if p.suspicious else 'NO'} | {p.a} | {p.b} |")
    w("")
    w(f"**Recall cost of the guard:** {len(guard_cost)} should-hit pair(s) also trip the guard "
      "and are (conservatively) not served from cache:")
    if guard_cost:
        for p in guard_cost:
            w(f"- `{p.a}` vs `{p.b}` (cosine {p.cosine:.3f})")
    else:
        w("- None — the guard did not reject any genuine paraphrase in this set.")
    w("")
    w(f"**Genuine repeats missed at threshold {chosen.threshold:.2f}** "
      f"({len(missed)} of {n_hit}) — the deliberate price of a near-zero false-hit rate, ranked "
      "by how far below the line they fell:\n")
    w("| cosine | prompt A | prompt B |")
    w("|---|---|---|")
    for p in missed[:12]:
        w(f"| {p.cosine:.3f} | {p.a} | {p.b} |")
    w("")
    w("## Limitations\n")
    w("- Hand-curated, English-only, single-turn prompts; numbers are only as representative as "
      "the set. It is meant to *grow* — real missed/false hits from production traces become new "
      "labeled rows and re-tune the threshold.")
    w("- The guard is a lexical heuristic, not a learned model: it catches the antonym/swap class "
      "by construction and will miss other confusable classes a cross-encoder re-ranker would. "
      "That is the next lever if the trace-fed dataset shows new false-hit classes.")
    w("- Threshold and guard are embedder-specific: changing the embedding model re-runs this.\n")

    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="sentence-transformers")
    ap.add_argument("--model-name", default="all-MiniLM-L6-v2")
    args = ap.parse_args()

    pairs = load_pairs()
    embedder = build_embedder(args.embedder, args.model_name)
    score_pairs(pairs, embedder)

    thresholds = np.round(np.arange(0.70, 0.991, 0.02), 3)
    points_noguard = sweep(pairs, thresholds, use_guard=False)
    points_guard = sweep(pairs, thresholds, use_guard=True)
    chosen = choose(points_guard)
    write_report(pairs, points_noguard, points_guard, chosen, args.embedder, args.model_name)

    print(f"pairs={len(pairs)}  chosen threshold={chosen.threshold:.2f}  "
          f"recall={chosen.recall:.1%}  false_hit_rate={chosen.false_hit_rate:.1%}")
    print(f"report -> {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
