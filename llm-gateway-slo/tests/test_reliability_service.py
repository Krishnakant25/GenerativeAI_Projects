"""Phase 2 behavior at the service level: retries, breaker skipping, throttling."""

import random

import pytest

from gateway.config import BreakerSettings, RetrySettings
from gateway.reliability.breaker import BreakerState
from gateway.schemas import ChatCompletionRequest, ChatMessage
from gateway.service import GatewayError
from tests.conftest import make_config
from tests.mock_provider import OK, RATE_LIMIT, SERVER_ERROR, MockProvider


def _req():
    return ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content="hi")]
    )


def cfg_with_retry(max_attempts=3):
    return make_config(
        retry=RetrySettings(max_attempts=max_attempts, base_delay_s=0.0, max_delay_s=0.0)
    )


async def test_retry_recovers_on_same_provider(make_service):
    # Primary fails twice, then succeeds on the third try — no fallback needed.
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR, SERVER_ERROR, OK], reply="recovered"),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cfg=cfg_with_retry(3))
    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "recovered"
    assert providers["primary"].calls == 3
    assert providers["secondary"].calls == 0


async def test_retries_exhaust_then_fall_over(make_service):
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR], reply="never"),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cfg=cfg_with_retry(2))
    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "B"
    assert providers["primary"].calls == 2  # tried twice before giving up


async def test_open_breaker_skips_provider_without_calling(make_service):
    # Threshold 1: one failure opens the breaker. Second request must skip primary entirely.
    cfg = make_config(
        retry=RetrySettings(max_attempts=1, base_delay_s=0.0, max_delay_s=0.0),
        breaker=BreakerSettings(fail_threshold=1, window_s=30, cooldown_s=15),
    )
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR], reply="x"),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cfg=cfg)

    await service.complete(_req())  # trips primary's breaker
    assert service.breaker("primary").state == BreakerState.OPEN
    calls_after_trip = providers["primary"].calls

    await service.complete(_req())  # should not touch primary at all
    assert providers["primary"].calls == calls_after_trip


async def test_rate_limit_throttles_provider_via_retry_after(make_service):
    clock_t = {"now": 1000.0}
    cfg = make_config(retry=RetrySettings(max_attempts=1, base_delay_s=0.0, max_delay_s=0.0))
    providers = {
        "primary": MockProvider("primary", [RATE_LIMIT], retry_after=42.0),
        "secondary": MockProvider("secondary", [OK], reply="B"),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cfg=cfg, clock=lambda: clock_t["now"])

    resp = await service.complete(_req())
    assert resp.choices[0].message.content == "B"  # fell over to secondary
    breaker = service.breaker("primary")
    assert breaker.state == BreakerState.OPEN

    # Still throttled just before Retry-After elapses; half-open just after.
    clock_t["now"] += 41.0
    assert breaker.allow() is False
    clock_t["now"] += 2.0
    assert breaker.state == BreakerState.HALF_OPEN


async def test_all_open_returns_502(make_service):
    cfg = make_config(
        retry=RetrySettings(max_attempts=1, base_delay_s=0.0, max_delay_s=0.0),
        breaker=BreakerSettings(fail_threshold=1, window_s=30, cooldown_s=15),
    )
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR]),
        "secondary": MockProvider("secondary", [SERVER_ERROR]),
        "local": MockProvider("local", [SERVER_ERROR]),
    }
    service = make_service(providers, cfg=cfg)
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req())
    assert exc.value.status_code == 502
    # A second request should fail fast — every breaker is open now.
    with pytest.raises(GatewayError):
        await service.complete(_req())


async def test_backoff_is_bounded_and_jittered():
    from gateway.reliability.retry import RetryPolicy

    policy = RetryPolicy(max_attempts=5, base_delay_s=0.1, max_delay_s=1.0)
    rng = random.Random(0)
    samples = [policy.backoff(i, rng) for i in range(6)]
    assert all(0 <= s <= 1.0 for s in samples)          # never exceeds max_delay
    assert samples[0] <= 0.1 and samples[1] <= 0.2       # early windows are small
