"""PLAN.md R0 exit criterion: the gateway serves real traffic through StaticRouter.

These drive the gateway's actual ChatService — not a stand-in — so the seam is proven
against the real request path (routing → breaker → fallback → normalize → trace), which
is the only thing that makes R0 "done".
"""

from __future__ import annotations

import pytest

pytest.importorskip("gateway", reason="requires: pip install -e ../llm-gateway-slo")

from gateway.service import ChatService  # noqa: E402

from llm_router.static import StaticRouter  # noqa: E402


def _service(config, providers, tier: str) -> ChatService:
    return ChatService(config, providers, StaticRouter(tier=tier), traces=None)


async def test_gateway_serves_a_request_through_the_router(
    tier_config, tier_providers, chat_request
):
    response = await _service(tier_config, tier_providers, "standard").complete(chat_request)

    assert response.choices[0].message.content == "answered by standard"
    assert tier_providers["standard"].calls == ["m-standard"]
    # Every other tier stayed untouched — the router picked one rung, not a chain of them.
    assert all(p.calls == [] for name, p in tier_providers.items() if name != "standard")


async def test_switching_the_router_switches_the_serving_tier(
    tier_config, tier_providers, chat_request
):
    """Swapping the strategy is the entire integration surface — no gateway change needed."""
    await _service(tier_config, tier_providers, "trivial").complete(chat_request)
    assert tier_providers["trivial"].calls == ["m-trivial"]

    await _service(tier_config, tier_providers, "reasoning").complete(chat_request)
    assert tier_providers["reasoning"].calls == ["m-reasoning"]


async def test_routing_reason_reaches_the_trace(
    tier_config, tier_providers, chat_request, tmp_path
):
    """`routing_reason` / `policy_version` must survive to the trace row, or the router's
    benchmark and shadow reports have nothing to read (ARCHITECTURE.md §2-③)."""
    from gateway.tracing import TraceStore

    store = TraceStore(str(tmp_path / "traces.db"))
    await store.start()
    try:
        service = ChatService(tier_config, tier_providers, StaticRouter(tier="complex"), store)
        await service.complete(chat_request)
        await store.flush()

        import aiosqlite

        async with aiosqlite.connect(store.db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await (await db.execute("SELECT * FROM traces")).fetchall()
    finally:
        await store.stop()

    assert len(rows) == 1
    assert rows[0]["routing_reason"] == "static:complex"
    assert rows[0]["policy_version"] == "static-v0"


async def test_unroutable_tier_surfaces_as_an_error_not_a_wrong_answer(
    tier_config, tier_providers, chat_request
):
    from gateway.service import GatewayError

    del tier_config.models["tier-complex"]
    service = _service(tier_config, tier_providers, "complex")

    with pytest.raises(GatewayError) as exc:
        await service.complete(chat_request)
    assert exc.value.status_code == 404
    assert all(p.calls == [] for p in tier_providers.values())
