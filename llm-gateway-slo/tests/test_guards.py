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
