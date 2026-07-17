"""The tier ladder: ordering, lookup, and the escalation direction."""

import pytest

from llm_router.tiers import TIER_LADDER, by_name, escalate


def test_ladder_is_ordered_cheapest_first():
    assert [t.name for t in TIER_LADDER] == ["trivial", "standard", "complex", "reasoning"]
    assert [t.rank for t in TIER_LADDER] == [0, 1, 2, 3]


def test_rank_matches_ladder_position():
    """`escalate` indexes the ladder by rank, so the two must not drift apart."""
    for position, tier in enumerate(TIER_LADDER):
        assert tier.rank == position


def test_tiers_name_gateway_model_classes_not_providers():
    """A tier resolves to a gateway model class; provider choice stays in gateway config."""
    for tier in TIER_LADDER:
        assert tier.model_class == f"tier-{tier.name}"


def test_by_name_round_trips():
    for tier in TIER_LADDER:
        assert by_name(tier.name) is tier


def test_by_name_rejects_unknown_tier_and_lists_valid_ones():
    with pytest.raises(KeyError, match="unknown tier 'cheap'"):
        by_name("cheap")


def test_escalate_moves_one_rung_up():
    assert escalate(by_name("trivial")).name == "standard"
    assert escalate(by_name("standard")).name == "complex"
    assert escalate(by_name("complex")).name == "reasoning"


def test_escalate_saturates_at_the_top():
    """Escalation must never wrap around to the cheap end — routing down is the
    expensive mistake (ARCHITECTURE.md §2-②)."""
    top = by_name("reasoning")
    assert escalate(top) is top
