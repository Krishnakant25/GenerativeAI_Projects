"""StaticRouter — the trivial reference implementation of the gateway seam.

Pins every request to one configured tier, ignoring the prompt entirely. It exists for
two reasons:

1. It proves the plugin seam end to end before any classifier exists (PLAN.md R0 exit).
2. It is the **control**. "Always route to `trivial`" and "always route to `reasoning`"
   bracket the cost/quality trade-off: the cheap end is the cost floor at unusable
   quality, the expensive end is the all-big-model baseline the published benchmark
   measures savings against (PLAN.md R2). A classifier that cannot beat a StaticRouter
   on cost-at-quality has not earned its complexity.

Importing this module requires the gateway package (it implements the gateway's
interface). ``llm_router.tiers`` and the later pure modules stay gateway-free so they
can be unit-tested standalone.
"""

from __future__ import annotations

from gateway.config import GatewayConfig
from gateway.routing import Attempt, RoutingPlan, RoutingStrategy
from gateway.schemas import ChatCompletionRequest

from llm_router.tiers import Tier, by_name


class StaticRouter(RoutingStrategy):
    """Route every request to one fixed tier.

    :param tier: tier name (``trivial`` / ``standard`` / ``complex`` / ``reasoning``).
        Validated at construction — an unknown tier fails at startup rather than on the
        first request.
    """

    def __init__(self, tier: str = "standard"):
        self._tier: Tier = by_name(tier)

    @property
    def tier(self) -> Tier:
        return self._tier

    def plan(self, request: ChatCompletionRequest, config: GatewayConfig) -> RoutingPlan:
        model = config.models.get(self._tier.model_class)
        if model is None:
            # The tier isn't declared in the gateway's config. Return no route rather
            # than falling back to some other tier: silently serving a request from a
            # tier nobody chose is exactly the misroute this project exists to measure.
            return RoutingPlan(reason=f"static:{self._tier.name}:unconfigured")
        return RoutingPlan(
            attempts=[Attempt(step.provider, step.model) for step in model.chain],
            reason=f"static:{self._tier.name}",
            policy_version="static-v0",
        )
