"""Numeric faithfulness: every number in an answer must come from a tool or the question.

The copilot's rule is that the LLM never does arithmetic. This module enforces it after
the fact: it extracts the numbers from the final answer and checks each against the
numbers in the tool results and in the user's question.

A number x shown with d decimals is supported by a source value s when x equals s rounded
to d decimals (half a unit in the last place, plus float slack), also allowing for
percentages (x% = s, or x = s%) and thousands separators. Integer values 0-10 (also
written "1.00") are exempt: they are counts, labels and unit conventions ("3 positions",
"1-day", "per 1.00 change") far more often than results.

This is deliberately strict. A model that multiplies a tool's price by 25 itself produces
an unsupported number even when the multiplication is right: the engine, not the LLM, owns
every figure.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_NUM = re.compile(r"(?<![\w.])[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(%?)")
EXEMPT_INTEGERS = set(range(0, 11))


@dataclass(frozen=True)
class Number:
    text: str
    value: float
    decimals: int
    percent: bool


def extract_numbers(text: str) -> list[Number]:
    out = []
    for m in _NUM.finditer(text):
        raw = m.group(0)
        pct = raw.endswith("%")
        body = raw.rstrip("%").replace(",", "").replace("−", "-").lstrip("+")
        try:
            value = float(body)
        except ValueError:
            continue
        mant = body.split("e")[0].split("E")[0]
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        out.append(Number(raw, value, decimals, pct))
    return out


def source_values(obj) -> list[float]:
    """Every number inside a tool result (nested JSON) or a text."""
    if isinstance(obj, str):
        try:
            return source_values(json.loads(obj))
        except (ValueError, TypeError):
            return [n.value for n in extract_numbers(obj)]
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in source_values(x)]
    if isinstance(obj, list | tuple):
        return [v for x in obj for v in source_values(x)]
    return []


def _matches(n: Number, s: float) -> bool:
    tol = 0.5 * 10 ** (-n.decimals) * (1 + 1e-9) + 1e-12
    candidates = [s, -s]
    if n.percent or n.decimals <= 2:  # "17.2%" or "17.2 vol points" for s = 0.172
        candidates += [100 * s, -100 * s]
    if n.percent:
        candidates += [s]  # tool already in percent units
    return any(abs(n.value - c) <= tol for c in candidates)


def unsupported_numbers(answer: str, sources: list) -> list[str]:
    values = [v for src in sources for v in source_values(src)]
    bad = []
    for n in extract_numbers(answer):
        if not n.percent and n.value.is_integer() and abs(n.value) in EXEMPT_INTEGERS:
            continue
        if not any(_matches(n, s) for s in values):
            bad.append(n.text)
    return bad


# ---------- input provenance: the model must not invent tool arguments ----------

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a year": 1,
          "half": 0.5, "quarter": 0.25}  # fmt: skip
# Unit conversions a correct call may apply to a number in the question:
# 20% -> 0.2, 6 months -> 0.5, 30 days -> 30/365, 2 weeks -> 2/52.
_CONVERSIONS = (1.0, 0.01, 1 / 12, 1 / 365, 1 / 52, 1 / 252)


def _question_values(question: str) -> list[float]:
    vals = [n.value for n in extract_numbers(question)]
    low = question.lower()
    vals += [v for w, v in _WORDS.items() if re.search(rf"\b{w}\b", low)]
    return vals


def _leaves(obj, path=""):
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, int | float):
        yield path, float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list | tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")


def schema_defaults(schema: dict) -> list[float]:
    """Every numeric default in a JSON schema: passing one explicitly invents nothing."""
    out = []
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k == "default":
                out += [x for _, x in _leaves({"d": v})]
            else:
                out += schema_defaults(v)
    elif isinstance(schema, list):
        for v in schema:
            out += schema_defaults(v)
    return out


def unsupported_inputs(arguments: dict, question: str, prior_results: list,
                       defaults: list[float] = ()) -> list[str]:  # fmt: skip
    """Tool arguments whose numbers appear nowhere the model could have taken them from.

    Allowed: 0 and 1 (neutral defaults: no dividend, quantity one, one day), numbers in the
    question (with the unit conversions above and either sign), numbers returned by
    earlier tool calls, and the tool schema's own defaults (e.g. a model passing the
    documented n = 1000 explicitly). Everything else was invented: a volatility nobody gave, a
    3-month expiry nobody asked about, Heston parameters out of thin air.
    """
    base = _question_values(question) + [v for r in prior_results for v in source_values(r)]
    allowed = [s * c for s in base for c in _CONVERSIONS] + list(defaults)
    bad = []
    for path, x in _leaves(arguments):
        if x in (0.0, 1.0):
            continue
        tol = 1e-6 + 2e-3 * abs(x)  # 0.0833 for 1/12, 0.25 for 3/12, 0.082 for 30/365
        if not any(abs(abs(x) - abs(a)) <= tol for a in allowed):
            bad.append(f"{path}={x:g}")
    return bad
