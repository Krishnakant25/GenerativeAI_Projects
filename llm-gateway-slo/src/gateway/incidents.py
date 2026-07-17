"""Incident history for the status page — rendered from the postmortem files.

Incidents are part of the product (ARCHITECTURE.md §1): the status page lists the blameless
postmortems in ``docs/postmortems/`` so the reliability story includes what broke and how it was
handled, not just the green numbers. The template file is skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TITLE = re.compile(r"^#\s+(.*)$", re.MULTILINE)
_DATE = re.compile(r"^\s*-\s*\*\*Date:\*\*\s*(.+?)\s*$", re.MULTILINE)
_SEVERITY = re.compile(r"^\s*-\s*\*\*Severity:\*\*\s*(.+?)\s*$", re.MULTILINE)
_SUMMARY_H = re.compile(r"^##\s+Summary\s*$", re.MULTILINE)


@dataclass
class Incident:
    title: str
    date: str
    severity: str
    summary: str
    slug: str


def load_incidents(postmortems_dir: str | Path) -> list[Incident]:
    directory = Path(postmortems_dir)
    if not directory.is_dir():
        return []
    incidents = []
    for path in sorted(directory.glob("*.md"), reverse=True):
        if path.name == "template.md":
            continue
        incidents.append(_parse(path))
    return incidents


def _parse(path: Path) -> Incident:
    text = path.read_text(encoding="utf-8")
    title = _first(_TITLE, text) or path.stem
    date = _first(_DATE, text) or "unknown"
    severity = _first(_SEVERITY, text) or "—"
    return Incident(
        title=title.strip().removeprefix("Postmortem:").strip(),
        date=date,
        severity=severity,
        summary=_summary(text),
        slug=path.stem,
    )


def _first(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text)
    return m.group(1) if m else None


def _summary(text: str) -> str:
    """First non-empty line under the ## Summary heading, if present."""
    m = _SUMMARY_H.search(text)
    if not m:
        return ""
    for line in text[m.end():].splitlines():
        if line.strip():
            return line.strip()
    return ""
