"""Phase 4 at the service level: budget, PII redaction, rate limit, and alerts end-to-end."""

import pytest

from gateway.config import (
    BudgetSettings,
    KeyPolicy,
    PIISettings,
    RateLimitSettings,
    RetrySettings,
    _hash_key,
)
from gateway.providers.base import Provider, ProviderResult
from gateway.ratelimit import RateLimiter
from gateway.schemas import ChatCompletionRequest, ChatMessage, Usage
from gateway.service import GatewayError
from tests.conftest import make_config
from tests.mock_provider import OK, MockProvider


def _policy(**kw) -> KeyPolicy:
    base = dict(name="k", key_hash=_hash_key("x"), models=["chat-default"])
    base.update(kw)
    return KeyPolicy(**base)


def _req(content="hello"):
    return ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content=content)]
    )


class CapturingProvider(Provider):
    """Echoes the last user message back, and records what it received (post-redaction)."""

    name = "primary"

    def __init__(self):
        self.seen: list[str] = []

    async def complete(self, model, request, timeout):
        content = request.messages[-1].content
        self.seen.append(content)
        return ProviderResult(
            content=content,
            usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            provider_model=model,
        )

    async def aclose(self):
        return None


_NO_RETRY = RetrySettings(max_attempts=1, base_delay_s=0, max_delay_s=0)


async def test_budget_requests_per_day_rejects_after_cap(make_service, budget_ledger):
    cfg = make_config(retry=_NO_RETRY)
    provider = MockProvider("primary", [OK], reply="ok")
    providers = {"primary": provider, "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    service = make_service(providers, cfg=cfg, budget=budget_ledger)
    policy = _policy(budget=BudgetSettings(requests_per_day=2))

    await service.complete(_req(), policy=policy)
    await service.complete(_req(), policy=policy)
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req(), policy=policy)
    assert exc.value.status_code == 429
    assert provider.calls == 2  # rejected request never reached a provider


async def test_pii_redacted_before_provider_and_restored_in_response(make_service):
    cfg = make_config(retry=_NO_RETRY)
    provider = CapturingProvider()
    providers = {"primary": provider, "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    service = make_service(providers, cfg=cfg)
    policy = _policy(pii=PIISettings(enabled=True, mode="redact"))

    resp = await service.complete(_req("email me at a@b.com"), policy=policy)
    # Provider saw the masked prompt, never the raw email.
    assert provider.seen[-1] == "email me at <PII_EMAIL_1>"
    # Client got the original value restored.
    assert resp.choices[0].message.content == "email me at a@b.com"


async def test_pii_block_mode_rejects_request(make_service):
    cfg = make_config(retry=_NO_RETRY)
    provider = MockProvider("primary", [OK])
    providers = {"primary": provider, "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    service = make_service(providers, cfg=cfg)
    policy = _policy(pii=PIISettings(enabled=True, mode="block"))

    with pytest.raises(GatewayError) as exc:
        await service.complete(_req("my card 4111 1111 1111 1111"), policy=policy)
    assert exc.value.status_code == 400
    assert provider.calls == 0  # blocked before egress


async def test_rate_limit_rejects_when_bucket_empty(make_service):
    cfg = make_config(retry=_NO_RETRY)
    providers = {"primary": MockProvider("primary", [OK]),
                 "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    now = {"t": 0.0}
    limiter = RateLimiter(clock=lambda: now["t"])
    service = make_service(providers, cfg=cfg, rate_limiter=limiter)
    policy = _policy(rate_limit=RateLimitSettings(rate_per_sec=1.0, burst=1))

    await service.complete(_req(), policy=policy)  # drains the single token
    with pytest.raises(GatewayError) as exc:
        await service.complete(_req(), policy=policy)
    assert exc.value.status_code == 429


async def test_budget_80pct_fires_alert(make_service, budget_ledger):
    cfg = make_config(retry=_NO_RETRY)
    providers = {"primary": MockProvider("primary", [OK]),
                 "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}

    events = []

    class RecordingAlerter:
        async def budget_warning(self, key_name, dimension):
            events.append((key_name, dimension))

        async def breaker_opened(self, provider):
            pass

    service = make_service(providers, cfg=cfg, budget=budget_ledger, alerter=RecordingAlerter())
    # Mock settles 15 tokens/request; cap 18 → the first request crosses 80% (>= 14.4).
    policy = _policy(budget=BudgetSettings(tokens_per_day=18))

    await service.complete(_req(), policy=policy)
    assert ("k", "tokens_per_day") in events
