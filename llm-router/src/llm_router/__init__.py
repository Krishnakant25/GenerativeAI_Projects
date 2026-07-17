"""llm-router — decide which model tier should answer a request.

The router plugs into ``llm-gateway-slo`` as a ``RoutingStrategy`` (see
``ARCHITECTURE.md``): the router decides *which tier*, the gateway guarantees *the tier
answers*.

Only gateway-free names are exported here, so ``import llm_router`` works without the
gateway checked out. ``StaticRouter`` implements the gateway's interface and so lives
behind an explicit ``from llm_router.static import StaticRouter``.
"""

from llm_router.tiers import TIER_LADDER, Tier, by_name, escalate

__all__ = ["Tier", "TIER_LADDER", "by_name", "escalate"]
__version__ = "0.1.0"
