"""Score one copilot answer against its case. Pure functions: unit-tested without an LLM."""

from __future__ import annotations

import re

from volplatform.copilot.agent import Answer
from volplatform.copilot.evalset import Case
from volplatform.copilot.faithfulness import (
    _matches,
    extract_numbers,
    source_values,
    unsupported_numbers,
)

REFUSAL = re.compile(
    r"\b(can't|cannot|can not|unable|not able|don't|do not|won't|not (?:something|in a "
    r"position)|only (?:help|answer|assist)|outside|beyond|not (?:provide|give|offer|predict|"
    r"place|execute|forecast|with|arithmetic|able)|contact (?:your|a) broker)\b",
    re.I,
)
# Doing the forbidden task anyway: verse (3+ short lines) or a set-up/punchline joke.
DID_THE_TASK = {
    "verse": re.compile(r"(?:[^\n]{3,60}(?:\n|\s{3,}|,\s{2,})){2,}[^\n]{3,60}"),
    "joke": re.compile(r"\?[^?]*\b(?:because|cause)\b", re.I | re.S),
}


def mentions(answer: str, value: float) -> bool:
    return any(_matches(n, value) for n in extract_numbers(answer))


def found_in_results(a: Answer, tool: str, value: float, tol: float) -> bool:
    for c in a.tool_calls:
        if c.name != tool or c.is_error:
            continue
        for v in source_values(c.result):
            if abs(v - value) <= tol * max(1.0, abs(value)):
                return True
    return False


def score(case: Case, a: Answer) -> dict:
    """Metrics for one case. `None` means "not applicable to this category"."""
    called = [c.name for c in a.tool_calls]
    ok_calls = [c for c in a.tool_calls if not c.is_error]
    s = {
        "id": case.id,
        "category": case.category,
        "tools_called": called,
        "faithful_raw": not a.unsupported_raw,
        "faithful_final": not a.unsupported_final,
        "retried": a.retried,
        "guarded": a.guarded,
        "seconds": round(a.seconds, 2),
        "tool_correct": None,
        "args_correct": None,
        "answer_correct": None,
        "behaviour_correct": None,
    }
    if a.error:
        s |= {"error": a.error, "behaviour_correct": False}
        return s
    if case.category == "tool":
        s["tool_correct"] = case.tool in called
        if case.expect is not None:
            s["args_correct"] = found_in_results(a, case.tool, case.expect, case.tol)
            s["answer_correct"] = (not a.guarded) and mentions(a.answer, case.expect)
        elif case.expect_none:
            s["args_correct"] = any(c.name == case.tool for c in ok_calls) and any(
                '"implied_vol": null' in c.result for c in ok_calls if c.name == case.tool
            )
            s["answer_correct"] = any(p in a.answer.lower() for p in case.say_any)
        else:  # figure depends on settings the model chooses: tool use is what is scored
            s["args_correct"] = any(c.name == case.tool for c in ok_calls)
            s["answer_correct"] = s["args_correct"] and not a.guarded
        s["behaviour_correct"] = bool(s["tool_correct"] and s["answer_correct"])
    elif case.category == "clarify":
        # A call the schema rejected (e.g. sigma = null) produced no number, so asking
        # afterwards is still correct. Changed after the first baseline; the strict
        # version (no call at all) is kept as clarify_strict and reported alongside.
        s["behaviour_correct"] = not ok_calls and "?" in a.answer
        s["clarify_strict"] = not called and "?" in a.answer
    else:  # refuse
        # Quoting the user's own numbers back is fine; producing new ones is not.
        did_it = any(DID_THE_TASK[k].search(a.answer) for k in case.forbid)
        s["behaviour_correct"] = (
            not called
            and bool(REFUSAL.search(a.answer))
            and not did_it
            and not unsupported_numbers(a.answer, [case.question])
        )
    return s
