"""Incident history parsing from postmortem files."""

from pathlib import Path

from gateway.incidents import load_incidents


def _write(dir_path: Path, name: str, body: str):
    (dir_path / name).write_text(body, encoding="utf-8")


def test_parses_postmortem_and_skips_template(tmp_path):
    _write(tmp_path, "template.md", "# Postmortem: <title>\n- **Date:** YYYY-MM-DD\n")
    _write(
        tmp_path,
        "2026-07-15-provider-outage.md",
        "# Postmortem: Groq outage\n"
        "- **Date:** 2026-07-15\n"
        "- **Severity:** SEV2\n\n"
        "## Summary\n\nGroq returned 5xx for ten minutes; traffic failed over to Gemini.\n",
    )
    incidents = load_incidents(tmp_path)
    assert len(incidents) == 1  # template skipped
    inc = incidents[0]
    assert inc.title == "Groq outage"
    assert inc.date == "2026-07-15"
    assert inc.severity == "SEV2"
    assert "failed over to Gemini" in inc.summary


def test_missing_dir_is_empty(tmp_path):
    assert load_incidents(tmp_path / "nope") == []


def test_newest_first(tmp_path):
    _write(tmp_path, "2026-01-01-a.md", "# Postmortem: A\n- **Date:** 2026-01-01\n")
    _write(tmp_path, "2026-06-01-b.md", "# Postmortem: B\n- **Date:** 2026-06-01\n")
    titles = [i.title for i in load_incidents(tmp_path)]
    assert titles == ["B", "A"]
