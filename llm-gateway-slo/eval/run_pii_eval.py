"""PII eval: measure the redaction regex pack's per-type recall and over-redaction, honestly.

No "100%" claims (per ARCHITECTURE.md §4). This runs the redactor over a labeled set of prompts
with planted PII, reports **recall per PII type** (did we mask the planted value) and the
**over-redaction rate** on clean prompts (did we mask something that wasn't PII), and lists every
miss and false positive so the gaps are visible. Regenerate with `python eval/run_pii_eval.py`.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gateway.pii import redact  # noqa: E402

DATA = ROOT / "eval" / "data" / "pii_samples.jsonl"
REPORT = ROOT / "docs" / "pii-eval.md"


def load_samples() -> list[dict]:
    return [
        json.loads(line)
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    samples = load_samples()

    caught: dict[str, int] = defaultdict(int)
    planted: dict[str, int] = defaultdict(int)
    misses: list[tuple[str, str, str]] = []  # (type, value, text)
    false_positives: list[tuple[str, str]] = []  # (redacted_span_value, text)
    clean_total = 0
    clean_over_redacted = 0

    for s in samples:
        result = redact(s["text"])
        redacted_values = set(result.mapping.values())
        entities = s["entities"]

        if not entities:
            clean_total += 1
            if result.found:
                clean_over_redacted += 1
                for val in result.mapping.values():
                    false_positives.append((val, s["text"]))
            continue

        for ent in entities:
            planted[ent["type"]] += 1
            # Caught if the exact planted value was masked (possibly as a substring of a span).
            if any(ent["value"] in v or v in ent["value"] for v in redacted_values):
                caught[ent["type"]] += 1
            else:
                misses.append((ent["type"], ent["value"], s["text"]))

    _write_report(planted, caught, misses, false_positives, clean_total, clean_over_redacted)

    total_planted = sum(planted.values())
    total_caught = sum(caught.values())
    print(f"samples={len(samples)}  planted={total_planted}  "
          f"recall={total_caught / total_planted:.1%}  "
          f"over-redaction={clean_over_redacted}/{clean_total}")
    print(f"report -> {REPORT.relative_to(ROOT)}")


def _write_report(planted, caught, misses, false_positives, clean_total, clean_over) -> None:
    lines = []
    w = lines.append
    total_planted = sum(planted.values())
    total_caught = sum(caught.values())

    w("# PII eval — regex redaction recall (v0.4)\n")
    w("**Why this exists:** PII is masked locally before a prompt leaves for an external provider.")
    w("We publish what the detector catches *and what it misses* — no 100% claims. Regenerate with")
    w("`python eval/run_pii_eval.py`.\n")
    w("## Setup\n")
    w("- Detector: the regex pack in `gateway/pii.py` (EMAIL, PAN, CREDIT_CARD, AADHAAR, PHONE).")
    w("- NER for names (Presidio) is **not** in this build — per DECISIONS.md D4 we ship regex")
    w("  first and measure it. Name detection is therefore out of scope here and unmeasured.")
    w(f"- Dataset: `eval/data/pii_samples.jsonl` — {total_planted} planted entities plus")
    w(f"  {clean_total} clean prompts (to catch over-redaction).\n")
    w("## Recall per type\n")
    w("| PII type | Recall | Caught / planted |")
    w("|---|---|---|")
    for pii_type in sorted(planted):
        c, p = caught.get(pii_type, 0), planted[pii_type]
        w(f"| {pii_type} | {c / p:.0%} | {c}/{p} |")
    w(f"| **overall** | **{total_caught / total_planted:.1%}** | {total_caught}/{total_planted} |")
    w("")
    w("## Over-redaction (false positives on clean prompts)\n")
    rate = clean_over / clean_total if clean_total else 0.0
    w(f"- {clean_over} of {clean_total} clean prompts had something masked "
      f"(**{rate:.1%}** over-redaction rate). Over-redaction is safer than a leak but degrades")
    w("  answers, so it is tracked, not ignored.")
    if false_positives:
        w("\n| wrongly masked span | prompt |")
        w("|---|---|")
        for val, text in false_positives:
            w(f"| `{val}` | {text} |")
    else:
        w("- No clean prompt was over-redacted in this set.")
    w("")
    w("## Misses (planted PII we did not catch)\n")
    if misses:
        w("| type | value | prompt |")
        w("|---|---|---|")
        for pii_type, value, text in misses:
            w(f"| {pii_type} | `{value}` | {text} |")
    else:
        w("- None in this set. That is **not** a claim of perfection — see limitations.")
    w("")
    w("## Limitations\n")
    w("- Regex-only: no names, addresses, or free-form identifiers. A cross-check with NER")
    w("  (Presidio) is the documented next step (DECISIONS.md D4).")
    w("- English/Indian-identifier focus; other national ID formats are not covered.")
    w("- The dataset is small and hand-authored; recall figures are indicative, not a guarantee.")
    w("  Real leaks/over-redactions found in production traces should be added as new rows.\n")

    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
