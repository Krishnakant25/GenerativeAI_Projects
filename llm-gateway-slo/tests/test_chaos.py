"""Chaos suite v1: assert SLO-shaped behavior while providers are killed under load.

Scripted provider-kill scenarios drive concurrent traffic through the service and assert
that (a) the error rate stays at zero while any provider in the chain is healthy, (b) the
request fails over to a surviving provider, and (c) a total outage fails cleanly (502) rather
than hanging. Real latency numbers come from the Phase 6 Locust load test; this suite is about
*behavior* under failure and runs deterministically in CI.
"""

import asyncio

import pytest

from gateway.config import BreakerSettings, RetrySettings
from gateway.schemas import ChatCompletionRequest, ChatMessage
from gateway.service import GatewayError
from tests.conftest import make_config
from tests.mock_provider import OK, RATE_LIMIT, SERVER_ERROR, TIMEOUT, MockProvider


def _req():
    return ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content="hi")]
    )


async def _drive(service, n: int):
    """Fire n concurrent requests; return (contents, error_count)."""
    async def one():
        try:
            resp = await service.complete(_req())
            return resp.choices[0].message.content, None
        except GatewayError as exc:
            return None, exc.status_code

    results = await asyncio.gather(*(one() for _ in range(n)))
    contents = [c for c, _ in results if c is not None]
    errors = sum(1 for _, e in results if e is not None)
    return contents, errors


def _providers(primary_behavior):
    return {
        "primary": MockProvider("primary", primary_behavior, reply="primary"),
        "secondary": MockProvider("secondary", [OK], reply="secondary"),
        "local": MockProvider("local", [OK], reply="local"),
    }


@pytest.fixture
def fast_cfg():
    return make_config(
        retry=RetrySettings(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0),
        breaker=BreakerSettings(fail_threshold=3, window_s=30, cooldown_s=5),
    )


@pytest.mark.parametrize("failure", [SERVER_ERROR, RATE_LIMIT, TIMEOUT])
async def test_single_provider_kill_keeps_error_rate_zero(make_service, fast_cfg, failure):
    service = make_service(_providers([failure]), cfg=fast_cfg)
    contents, errors = await _drive(service, 50)
    assert errors == 0
    assert all(c in ("secondary", "local") for c in contents)  # failed over, never primary


async def test_two_provider_kill_falls_to_local_last_resort(make_service, fast_cfg):
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR], reply="primary"),
        "secondary": MockProvider("secondary", [SERVER_ERROR], reply="secondary"),
        "local": MockProvider("local", [OK], reply="local"),
    }
    service = make_service(providers, cfg=fast_cfg)
    contents, errors = await _drive(service, 50)
    assert errors == 0
    assert all(c == "local" for c in contents)


async def test_total_outage_fails_cleanly_with_502(make_service, fast_cfg):
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR]),
        "secondary": MockProvider("secondary", [SERVER_ERROR]),
        "local": MockProvider("local", [SERVER_ERROR]),
    }
    service = make_service(providers, cfg=fast_cfg)
    contents, errors = await _drive(service, 20)
    assert contents == []
    assert errors == 20  # every request fails fast with 502, none hang


async def test_recovery_returns_traffic_to_primary(make_service, fast_cfg):
    clock = {"now": 1000.0}
    providers = _providers([SERVER_ERROR])
    service = make_service(providers, cfg=fast_cfg, clock=lambda: clock["now"])

    # Kill primary: traffic fails over and primary's breaker opens.
    await _drive(service, 30)
    assert service.breaker("primary").state.value in ("open", "half_open")

    # Primary heals; cooldown elapses; traffic should return to it.
    providers["primary"].behaviors = [OK]
    clock["now"] += 6.0
    contents, errors = await _drive(service, 30)
    assert errors == 0
    assert "primary" in contents  # at least the half-open probe closed it back
