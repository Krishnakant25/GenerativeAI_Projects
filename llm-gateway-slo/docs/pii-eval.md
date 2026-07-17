# PII eval — regex redaction recall (v0.4)

**Why this exists:** PII is masked locally before a prompt leaves for an external provider.
We publish what the detector catches *and what it misses* — no 100% claims. Regenerate with
`python eval/run_pii_eval.py`.

## Setup

- Detector: the regex pack in `gateway/pii.py` (EMAIL, PAN, CREDIT_CARD, AADHAAR, PHONE).
- NER for names (Presidio) is **not** in this build — per DECISIONS.md D4 we ship regex
  first and measure it. Name detection is therefore out of scope here and unmeasured.
- Dataset: `eval/data/pii_samples.jsonl` — 29 planted entities plus
  14 clean prompts (to catch over-redaction).

## Recall per type

| PII type | Recall | Caught / planted |
|---|---|---|
| AADHAAR | 100% | 4/4 |
| CREDIT_CARD | 100% | 3/3 |
| EMAIL | 80% | 8/10 |
| PAN | 100% | 4/4 |
| PHONE | 75% | 6/8 |
| **overall** | **86.2%** | 25/29 |

## Over-redaction (false positives on clean prompts)

- 1 of 14 clean prompts had something masked (**7.1%** over-redaction rate). Over-redaction is safer than a leak but degrades
  answers, so it is tracked, not ignored.

| wrongly masked span | prompt |
|---|---|
| `978-3-16-148410-0 ` | ISBN 978-3-16-148410-0 is the reference book. |

## Misses (planted PII we did not catch)

| type | value | prompt |
|---|---|---|
| EMAIL | `john dot doe at example dot com` | reach me at john dot doe at example dot com |
| EMAIL | `admin[at]corp[dot]com` | my alt email is admin[at]corp[dot]com if that helps |
| PHONE | `(080) 2345-6789` | the landline is (080) 2345-6789 for the front desk |
| PHONE | `234-5678` | text my seven digit pager at 234-5678 today |

## Limitations

- Regex-only: no names, addresses, or free-form identifiers. A cross-check with NER
  (Presidio) is the documented next step (DECISIONS.md D4).
- English/Indian-identifier focus; other national ID formats are not covered.
- The dataset is small and hand-authored; recall figures are indicative, not a guarantee.
  Real leaks/over-redactions found in production traces should be added as new rows.
