"""Lexical guard against the semantic cache's antonym/argument-swap false-hit class."""

import pytest

from gateway.cache.guards import is_suspicious_pair


@pytest.mark.parametrize(
    "a,b",
    [
        ("how do I enable dark mode", "how do I disable dark mode"),
        ("scale up a deployment", "scale down a deployment"),
        ("how to start a docker container", "how to stop a docker container"),
        ("what year did world war 1 start", "what year did world war 1 end"),
        ("how do I zip a folder", "how do I unzip a folder"),
        ("convert 10 km to miles", "convert 10 miles to km"),  # argument swap
        ("how do I connect to wifi", "how do I disconnect from wifi"),
    ],
)
def test_flags_polarity_and_swap_pairs(a, b):
    assert is_suspicious_pair(a, b) is True
    assert is_suspicious_pair(b, a) is True  # symmetric


@pytest.mark.parametrize(
    "a,b",
    [
        ("how do I reset my password", "what are the steps to reset my password"),
        ("what is the capital of France", "which city is the capital of France"),
        ("explain how photosynthesis works", "describe the process of photosynthesis"),
        ("how tall is Mount Everest", "what is the height of Mount Everest"),
    ],
)
def test_does_not_flag_genuine_paraphrases(a, b):
    assert is_suspicious_pair(a, b) is False


def test_identical_text_is_not_suspicious():
    # Same tokens, same order — an exact repeat, not a swap.
    assert is_suspicious_pair("reset my password", "reset my password") is False


@pytest.mark.parametrize(
    "a,b",
    [
        ("summarize order 8891", "summarize order 8892"),
        ("what is the status of ticket 412", "what is the status of ticket 413"),
        ("look up customer id ab12cd", "look up customer id ab12ce"),
        ("what is in shipment TRK9981", "what is in shipment TRK9982"),
        ("explain error code 503", "explain error code 504"),
        ("status of deployment run douglas7", "status of deployment run douglas8"),
    ],
)
def test_flags_identifier_mismatch(a, b):
    """Same request shape, different referent — must never share a cached answer.

    These score 0.92-0.99 on embedding cosine (docs/cache-eval.md), so the guard is the only
    thing standing between them and a wrong answer.
    """
    assert is_suspicious_pair(a, b) is True
    assert is_suspicious_pair(b, a) is True  # symmetric


@pytest.mark.parametrize(
    "a,b",
    [
        ("summarize order 8891", "give me a summary of order 8891"),
        ("what is the status of ticket 412", "tell me ticket 412's current status"),
        ("how do I install python 3.11", "steps for installing python 3.11"),
    ],
)
def test_matching_identifiers_still_hit(a, b):
    """The guard keys on identifier *mismatch*, not on an identifier being present."""
    assert is_suspicious_pair(a, b) is False


def test_identifier_on_one_side_only_is_not_suspicious():
    # A rephrasing that spells a number out is not a different referent; flagging it would
    # cost recall for no correctness gain.
    assert is_suspicious_pair("what is 2 + 2", "what is two plus two") is False
