"""ChatService: fallback-chain behavior against the mock provider harness."""

import pytest

from gateway.schemas import ChatCompletionRequest, ChatMessage
from gateway.service import GatewayError
from tests.mock_provider import (
    BAD_REQUEST,
    MALFORMED,
    OK,
    RATE_LIMIT,
    SERVER_ERROR,
    TIMEOUT,
    MockProvider,
)


def _req(model="chat-default"):
    return ChatCompletionRequest(model=model, messages=[ChatMessage(role="user", content="hi")])


async def test_primary_success_no_fallback(make_service):
    providers = {
        "primary": MockProvider("primary", [OK], reply="A"),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers)
    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "A"
    assert providers["secondary"].calls == 0


@pytest.mark.parametrize("failure", [RATE_LIMIT, SERVER_ERROR, TIMEOUT, MALFORMED])
async def test_fallback_on_retryable_failure(make_service, failure):
    providers = {
        "primary": MockProvider("primary", [failure]),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, timeout_s=0.05 if failure == TIMEOUT else 30.0)
    if failure == TIMEOUT:
        providers["primary"].latency_s = 0.2
    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "B"
    assert providers["primary"].calls == 1
    assert providers["secondary"].calls == 1


async def test_bad_request_fails_fast_without_fallback(make_service):
    providers = {
        "primary": MockProvider("primary", [BAD_REQUEST]),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers)
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req())
    assert exc.value.status_code == 400
    assert providers["secondary"].calls == 0


async def test_all_providers_fail_raises_502(make_service):
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR]),
        "secondary": MockProvider("secondary", [SERVER_ERROR]),
        "local": MockProvider("local", [SERVER_ERROR]),
    }
    service = make_service(providers)
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req())
    assert exc.value.status_code == 502


async def test_unknown_model_class_raises_404(make_service):
    service = make_service({"primary": MockProvider("primary", [OK])})
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req(model="nope"))
    assert exc.value.status_code == 404


async def test_falls_through_to_local_last_resort(make_service):
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR]),
        "secondary": MockProvider("secondary", [RATE_LIMIT]),
        "local": MockProvider("local", [OK], reply="local-saved-us"),
    }
    service = make_service(providers)
    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "local-saved-us"


async def test_cost_metering_uses_provider_price(make_service, trace_store):
    # secondary priced 0.5 in / 1.0 out per Mtok; usage is 10 prompt + 5 completion.
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR]),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers)
    await service.complete(_req())
    await trace_store.stop()  # flush the async writer
    import aiosqlite

    async with aiosqlite.connect(trace_store._db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = [dict(r) async for r in await db.execute("SELECT * FROM traces")]
    assert len(rows) == 1
    row = rows[0]
    assert row["provider_used"] == "secondary"
    assert row["fallback_depth"] == 1
    expected = (10 * 0.5 + 5 * 1.0) / 1_000_000
    assert row["cost_usd"] == pytest.approx(expected)
