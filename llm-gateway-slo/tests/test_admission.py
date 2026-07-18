"""Priority admission + load shedding: unit, service-level, and HTTP-level behavior."""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from gateway.admission import AdmissionController, ShedError
from gateway.analytics import Analytics
from gateway.config import AdmissionSettings, KeyPolicy, _hash_key
from gateway.main import _configure, app
from gateway.schemas import ChatCompletionRequest, ChatMessage
from gateway.service import GatewayError
from tests.conftest import make_config
from tests.mock_provider import OK, MockProvider

ALL_QUEUE = {"interactive": 4, "standard": 4, "batch": 4}


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content="hi")]
    )


def _batch_policy(name: str = "batch-key") -> KeyPolicy:
    return KeyPolicy(
        name=name,
        key_hash=_hash_key("k"),
        models=["chat-default"],
        priority="batch",
    )


# -- unit: the controller ---------------------------------------------------


async def test_acquire_is_immediate_under_capacity():
    ac = AdmissionController(2, ALL_QUEUE)
    await ac.acquire("standard")
    await ac.acquire("interactive")
    assert ac.queued() == {"interactive": 0, "standard": 0, "batch": 0}
    ac.release()
    ac.release()


async def test_batch_sheds_immediately_when_saturated():
    ac = AdmissionController(1, {"interactive": 4, "standard": 4, "batch": 0})
    await ac.acquire("standard")
    with pytest.raises(ShedError) as exc:
        await ac.acquire("batch")
    assert exc.value.priority == "batch"
    ac.release()


async def test_full_queue_sheds():
    ac = AdmissionController(1, {"interactive": 4, "standard": 1, "batch": 0})
    await ac.acquire("standard")
    waiter = asyncio.create_task(ac.acquire("standard"))  # queues (depth 1 = cap)
    await asyncio.sleep(0)
    with pytest.raises(ShedError):
        await ac.acquire("standard")
    ac.release()
    await waiter
    ac.release()


async def test_waiters_wake_in_priority_order():
    ac = AdmissionController(1, ALL_QUEUE)
    await ac.acquire("standard")
    order: list[str] = []

    async def waiter(priority: str):
        await ac.acquire(priority)
        order.append(priority)

    tasks = [
        asyncio.create_task(waiter("batch")),
        asyncio.create_task(waiter("standard")),
        asyncio.create_task(waiter("interactive")),
    ]
    await asyncio.sleep(0)  # everyone enqueues while the slot is held
    for _ in tasks:
        ac.release()
        await asyncio.sleep(0)  # let the woken waiter run
    assert order == ["interactive", "standard", "batch"]
    ac.release()


async def test_cancelled_waiter_does_not_leak_a_slot():
    ac = AdmissionController(1, ALL_QUEUE)
    await ac.acquire("standard")
    waiter = asyncio.create_task(ac.acquire("standard"))
    await asyncio.sleep(0)
    waiter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiter
    ac.release()  # no live waiters → the slot must return to the pool
    await ac.acquire("standard")  # would hang/shed if the slot leaked
    ac.release()


# -- service level: shed maps to 429 + trace --------------------------------


async def test_shed_raises_429_and_traces_outcome(make_service, trace_store, config):
    cfg = config.model_copy(
        update={"admission": AdmissionSettings(max_concurrent=1, retry_after_s=2.0)}
    )
    providers = {
        "primary": MockProvider("primary", [OK], latency_s=0.2),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cfg=cfg)

    first = asyncio.create_task(service.complete(_request(), policy=_batch_policy()))
    await asyncio.sleep(0.05)  # first request is now holding the only slot
    with pytest.raises(GatewayError) as exc:
        await service.complete(_request(), policy=_batch_policy("batch-2"))
    assert exc.value.status_code == 429
    assert exc.value.retry_after_s == 2.0
    assert (await first).choices[0].message.content == "mock reply"

    await trace_store.flush()
    summary = await Analytics(trace_store.db_path).summary(3600)
    assert summary.shed == 1
    assert summary.success == 1
    assert summary.availability == 1.0  # sheds never count against the SLO


# -- HTTP level: 429 + Retry-After header -----------------------------------


async def test_http_shed_carries_retry_after_header(trace_store):
    cfg = make_config().model_copy(
        update={
            "admission": AdmissionSettings(max_concurrent=1, retry_after_s=1.0),
            "keys": [
                KeyPolicy(
                    name="local-dev",
                    key_hash=_hash_key("dev-key-local"),
                    models=["chat-default"],
                    priority="batch",
                )
            ],
        }
    )
    providers = {
        "primary": MockProvider("primary", [OK], latency_s=0.3),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    _configure(app, cfg, providers, trace_store)
    body = {"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"Authorization": "Bearer dev-key-local"}
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(
                client.post("/v1/chat/completions", headers=headers, json=body)
            )
            await asyncio.sleep(0.1)
            shed = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert shed.status_code == 429
            assert shed.headers["retry-after"] == "1"
            ok = await first
            assert ok.status_code == 200
    app.state.configured = False
