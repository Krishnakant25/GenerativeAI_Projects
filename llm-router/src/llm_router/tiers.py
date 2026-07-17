"""The tier ladder — the router's core vocabulary.

A *tier* is a rung on a cost/capability ladder, cheapest first (DECISIONS.md D3: four
classes mapping 1:1 to the four tiers; D4: the initial model ladder). The router's only
job is picking a rung.

A tier deliberately does **not** name a provider or a model. It names a *gateway model
class*; the gateway's versioned YAML config maps that class to a provider fallback chain.
That split matters:

- the gateway keeps its "config changes are deploys, not runtime edits" property;
- swapping the model behind a tier (D4 says to expect this whenever providers change) is
  a gateway config deploy, not a router code change;
- the router stays honest about its scope — it picks *which tier*, the gateway guarantees
  *the tier answers* (ARCHITECTURE.md §2-④).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tier:
    """One rung on the ladder. ``rank`` orders it: 0 is cheapest."""

    name: str
    model_class: str
    rank: int


# Cheapest first. `model_class` values must exist in the gateway's config; the deployment
# note in README.md lists the classes a gateway needs to declare to serve this ladder.
TIER_LADDER: tuple[Tier, ...] = (
    Tier(name="trivial", model_class="tier-trivial", rank=0),
    Tier(name="standard", model_class="tier-standard", rank=1),
    Tier(name="complex", model_class="tier-complex", rank=2),
    Tier(name="reasoning", model_class="tier-reasoning", rank=3),
)

_BY_NAME = {tier.name: tier for tier in TIER_LADDER}


def by_name(name: str) -> Tier:
    """Look up a tier by name. Raises ``KeyError`` with the valid names on a typo —
    a misconfigured tier should fail loudly at startup, not silently route somewhere."""
    try:
        return _BY_NAME[name]
    except KeyError:
        valid = ", ".join(_BY_NAME)
        raise KeyError(f"unknown tier '{name}'; valid tiers: {valid}") from None


def escalate(tier: Tier) -> Tier:
    """The next tier up, or ``tier`` itself if already at the top.

    The asymmetry this encodes is the project's central bet (ARCHITECTURE.md §2-②):
    routing up costs cents, routing down costs a wrong answer. Saturating at the top
    rather than wrapping around is the safe direction to fail.
    """
    if tier.rank >= len(TIER_LADDER) - 1:
        return tier
    return TIER_LADDER[tier.rank + 1]
