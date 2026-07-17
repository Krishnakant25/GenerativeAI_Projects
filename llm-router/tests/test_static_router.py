"""StaticRouter: the reference implementation of the gateway's RoutingStrategy seam."""

from __future__ import annotations

import pytest

from llm_router.tiers import TIER_LADDER

pytest.importorskip("gateway", reason="requires: pip install -e ../llm-gateway-slo")

from gateway.routing import RoutingStrategy  # noqa: E402
from gateway.schemas import ChatCompletionRequest, ChatMessage  # noqa: E402

from llm_router.static import StaticRouter  # noqa: E402


def test_static_router_implements_the_gateway_interface():
    assert isinstance(StaticRouter(), RoutingStrategy)


def test_unknown_tier_fails_at_construction_not_first_request():
    with pytest.raises(KeyError, match="unknown tier 'gpt5'"):
        StaticRouter(tier="gpt5")


@pytest.mark.parametrize("tier", [t.name for t in TIER_LADDER])
def test_routes_every_request_to_its_configured_tier(tier, tier_config, chat_request):
    plan = StaticRouter(tier=tier).plan(chat_request, tier_config)
    assert [(a.provider, a.model) for a in plan.attempts] == [(tier, f"m-{tier}")]
    assert plan.reason == f"static:{tier}"
    assert plan.policy_version == "static-v0"


def test_ignores_prompt_content(tier_config):
    """The whole point of the control: the prompt does not influence the tier."""
    router = StaticRouter(tier="trivial")
    trivial = ChatCompletionRequest(
        model="auto", messages=[ChatMessage(role="user", content="hi")]
    )
    hard = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="prove the Riemann hypothesis")],
    )
    assert router.plan(trivial, tier_config).attempts == router.plan(hard, tier_config).attempts


def test_ignores_the_requested_model_class(tier_config, chat_request):
    """StaticRouter answers `model: "auto"` — it overrides the class the client asked for,
    which is what makes drop-in routing work (ARCHITECTURE.md §1)."""
    plan = StaticRouter(tier="complex").plan(chat_request, tier_config)
    assert chat_request.model == "auto"
    assert plan.attempts[0].provider == "complex"


def test_unconfigured_tier_returns_no_route_rather_than_another_tier(tier_config, chat_request):
    """If the gateway has no chain for the chosen tier, refuse to route. Silently serving
    from a tier nobody chose is the misroute class this project exists to measure."""
    del tier_config.models["tier-reasoning"]
    plan = StaticRouter(tier="reasoning").plan(chat_request, tier_config)
    assert plan.attempts == []
    assert not plan
    assert plan.reason == "static:reasoning:unconfigured"
