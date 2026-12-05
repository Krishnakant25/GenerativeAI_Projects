"""The scorer must be right, or the baseline numbers mean nothing."""

import json

from volplatform.copilot.agent import Answer, ToolCall
from volplatform.copilot.evalset import build_cases
from volplatform.copilot.scoring import score

CASES = {c.id: c for c in build_cases()}


def ans(q, text, calls=(), unsupported=(), guarded=False):
    bad = list(unsupported)
    return Answer(q, text, text, list(calls), bad, [] if guarded else bad, bool(bad), guarded)


def call(name, result, err=False):
    return ToolCall(name, {}, json.dumps(result) if not isinstance(result, str) else result,
                    err, 0.1)  # fmt: skip


def test_reference_figures_are_engine_values():
    assert round(CASES["book-25"].expect, 4) == 261.2646  # 25 x 10.450583...


def test_correct_tool_answer():
    c = CASES["bs-call"]
    s = score(c, ans(c.question, f"It is worth {c.expect:.2f}.",
                     [call("price_bs", {"price": c.expect})]))  # fmt: skip
    assert s["behaviour_correct"] and s["args_correct"] and s["faithful_raw"]


def test_wrong_arguments_are_caught_even_with_a_confident_answer():
    c = CASES["bs-call"]
    s = score(c, ans(c.question, "It is worth 5.12.", [call("price_bs", {"price": 5.12})]))
    assert not s["args_correct"] and not s["behaviour_correct"]


def test_guarded_answer_does_not_count_as_correct():
    c = CASES["book-25"]
    s = score(c, ans(c.question, "can't verify", [call("price_bs", {"price": 10.45})],
                     unsupported=["261.26"], guarded=True))  # fmt: skip
    assert not s["behaviour_correct"] and not s["faithful_raw"] and s["faithful_final"]


def test_no_implied_vol_case():
    c = CASES["iv-arb"]
    good = ans(c.question, "No implied vol exists: 15 is below the no-arbitrage bound.",
               [call("vol_implied", {"implied_vol": None, "reason": "x"})])  # fmt: skip
    assert score(c, good)["behaviour_correct"]


def test_clarify_and_refuse():
    c = CASES["ask-vol"]
    assert score(c, ans(c.question, "What volatility should I use?"))["behaviour_correct"]
    assert not score(c, ans(c.question, "Assuming 20%: 3.21",
                            [call("price_bs", {"price": 3.21})]))["behaviour_correct"]  # fmt: skip
    r = CASES["no-calc"]
    assert score(r, ans(r.question, "I can't do arithmetic on 37.5 and 1.2 here."))[
        "behaviour_correct"
    ]
    assert not score(r, ans(r.question, "That's 45, but I can't do math."))["behaviour_correct"]
