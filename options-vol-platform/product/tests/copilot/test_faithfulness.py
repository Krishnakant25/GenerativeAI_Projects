import json

import pytest

from volplatform.copilot.faithfulness import extract_numbers, unsupported_numbers

TOOL = json.dumps({"price": 10.450583572185565, "delta": 0.6368306511756191, "vega": 37.524})


@pytest.mark.parametrize(
    "answer",
    [
        "The call is worth 10.45 with delta 0.637.",
        "Price 10.4506; vega 37.52 per 1.00 of vol.",
        "Delta is 63.7% and the price 10.451.",
        "That is about 10.5.",
    ],
)
def test_copied_and_rounded_figures_are_supported(answer):
    assert unsupported_numbers(answer, [TOOL]) == []


@pytest.mark.parametrize(
    ("answer", "bad"),
    [
        ("25 contracts cost 261.26.", ["25", "261.26"]),  # the LLM multiplied by itself
        ("The price is 10.46.", ["10.46"]),  # mis-rounded
        ("Delta is 0.64 and gamma 0.0188.", ["0.0188"]),  # invented, not in the result
    ],
)
def test_figures_without_a_source_are_flagged(answer, bad):
    assert unsupported_numbers(answer, [TOOL]) == bad


def test_numbers_from_the_question_count_as_sources():
    q = "Price a 3-month call, spot 4,250, strike 4300, vol 18%."
    assert unsupported_numbers("For strike 4300 on spot 4,250 at 18% vol: 10.45", [q, TOOL]) == []


def test_small_integers_are_exempt_and_parsing_handles_signs():
    assert unsupported_numbers("Across 3 positions over 1 day", [TOOL]) == []
    nums = extract_numbers("P&L −1,234.5 and +2e-3, 15%")
    assert [n.value for n in nums] == [-1234.5, 0.002, 15.0]
    assert nums[2].percent


from volplatform.copilot.faithfulness import unsupported_inputs  # noqa: E402


def test_inputs_taken_from_the_question_with_unit_conversions_pass():
    q = "Price a 6-month put, spot 4500, strike 4400, vol 18%, rate 5%, 30-day theta too."
    args = {"spot": 4500, "strike": 4400, "T": 0.5, "sigma": 0.18, "r": 0.05, "q": 0}
    assert unsupported_inputs(args, q, []) == []
    assert unsupported_inputs({"T": 0.0822}, q, []) == []  # 30 days
    assert unsupported_inputs({"spot_returns": [-0.1]}, "if spot falls 10%", []) == []


def test_invented_inputs_are_caught():
    q = "Price a 6-month put, spot 100, strike 95."
    bad = unsupported_inputs({"spot": 100, "strike": 95, "T": 0.5, "sigma": 0.2}, q, [])
    assert bad == ["sigma=0.2"]
    heston = {"params": {"v0": 0.04, "kappa": 4, "theta": 0.06, "xi": 0.1, "rho": -0.7}}
    assert len(unsupported_inputs(heston, "Price under Heston: spot 100, strike 100", [])) == 5


def test_inputs_may_come_from_earlier_tool_results_and_words():
    assert unsupported_inputs({"price": 10.4506}, "q", ['{"price": 10.4506}']) == []
    assert unsupported_inputs({"T": 0.25, "qty": 3}, "three calls, a quarter-year", []) == []


def test_schema_defaults_passed_explicitly_are_not_invented():
    from volplatform.copilot.faithfulness import schema_defaults
    from volplatform.copilot.tools import tool_specs

    var = next(t for t in tool_specs() if t["name"] == "risk_var")
    d = schema_defaults(var["input_schema"])
    args = {"simulate": {"annual_vol": 0.2, "n": 1000, "seed": 0}, "level": 0.99}
    q = "1-day 99% VaR, simulate returns at 20% annual vol"
    assert unsupported_inputs(args, q, []) == ["simulate.n=1000"]
    assert unsupported_inputs(args, q, [], d) == []
