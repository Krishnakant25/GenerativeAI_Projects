"""PII redaction (ARCHITECTURE.md step ③) — local, pre-egress, reversible.

Sensitive spans are detected and replaced with stable placeholders (``<PII_EMAIL_1>``) *before*
the prompt leaves for an external provider, and restored in the response. Detection is a regex
pack tuned for the values this gateway most needs to protect — including Indian identifiers
(Aadhaar, PAN) that generic detectors miss. Optional NER (Presidio) for names is a future add
behind an extra; per DECISIONS.md D4 we ship the regex pack first and measure it honestly
(``docs/pii-eval.md``) rather than claim 100%.

Masking is reversible: within one request the same raw value always maps to the same placeholder,
so a model that echoes ``<PII_EMAIL_1>`` gets the real value restored. Because redaction is
deterministic, two requests that differ only in their PII values produce identical redacted text
— which is what lets the semantic cache stay PII-agnostic (it stores placeholders) while each
caller still gets *their own* values restored. The mapping lives only for the request and is
never written to traces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: structured / longer patterns first so a 16-digit card is not partly matched as a
# 12-digit Aadhaar, etc.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    # Indian PAN: 5 letters, 4 digits, 1 letter.
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    # Credit card: 13–16 digits, optionally space/dash grouped. Before Aadhaar so a 16-digit card
    # isn't partly matched as a 12-digit Aadhaar; the ≥13-digit floor leaves Aadhaar alone.
    ("CREDIT_CARD", re.compile(r"\b(?:[0-9][ -]?){13,16}\b")),
    # Aadhaar: 12 digits, optionally in 4-4-4 groups (not starting 0/1 per spec).
    ("AADHAAR", re.compile(r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b")),
    # Phone: +CC and/or 10-digit national, common separators. After card/Aadhaar to avoid overlap.
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){10}(?!\w)")),
]

_PLACEHOLDER = re.compile(r"<PII_[A-Z_]+_\d+>")


class Redactor:
    """Stateful redactor: feed multiple texts (e.g. the messages of one request) so placeholders
    share a namespace and the same value reuses its placeholder across all of them."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}  # placeholder -> original
        self._reverse: dict[str, str] = {}  # original -> placeholder
        self._counters: dict[str, int] = {}

    @property
    def found(self) -> bool:
        return bool(self.mapping)

    def feed(self, text: str) -> str:
        for label, pattern in _PATTERNS:
            text = self._apply_outside_placeholders(pattern, label, text)
        return text

    def _placeholder_for(self, label: str, value: str) -> str:
        if value in self._reverse:
            return self._reverse[value]
        self._counters[label] = self._counters.get(label, 0) + 1
        placeholder = f"<PII_{label}_{self._counters[label]}>"
        self.mapping[placeholder] = value
        self._reverse[value] = placeholder
        return placeholder

    def _apply_outside_placeholders(self, pattern: re.Pattern, label: str, text: str) -> str:
        """Run substitution but skip spans that are already placeholders from earlier patterns."""
        def _sub(match: re.Match) -> str:
            return self._placeholder_for(label, match.group(0))

        out, pos = [], 0
        for ph in _PLACEHOLDER.finditer(text):
            out.append(pattern.sub(_sub, text[pos : ph.start()]))
            out.append(ph.group(0))
            pos = ph.end()
        out.append(pattern.sub(_sub, text[pos:]))
        return "".join(out)


@dataclass
class RedactionResult:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return bool(self.mapping)


def redact(text: str) -> RedactionResult:
    """Convenience one-shot redaction of a single string."""
    r = Redactor()
    redacted = r.feed(text)
    return RedactionResult(text=redacted, mapping=dict(r.mapping))


def restore(text: str, mapping: dict[str, str]) -> str:
    """Inverse of redaction: put the original values back."""
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text
