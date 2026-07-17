"""Fixtures for the gateway seam.

These require the gateway package (`pip install -e ../llm-gateway-slo`); tests that use
them are skipped when it is absent, so `pytest` still runs the gateway-free suite on a
bare checkout.

The fake provider here is deliberately *not* the gateway's `tests.mock_provider`: that
lives in the gateway's test package, which isn't importable across repos and isn't part
of its published surface. The router depends on the gateway's real interfaces only.
"""

from __future__ import annotations

import pytest

pytest.importorskip("gateway", reason="requires: pip install -e ../llm-gateway-slo")

from gateway.config import (  # noqa: E402
    BreakerSettings,
    ChainStep,
    GatewayConfig,
    ModelClass,
    ProviderPrice,
    ProviderSettings,
    RetrySettings,
)
from gateway.providers.base import Provider, ProviderResult  # noqa: E402
from gateway.schemas import ChatCompletionRequest, Usage  # noqa: E402

from llm_router.tiers import TIER_LADDER  # noqa: E402


class FakeProvider(Provider):
    """Always-succeeds provider that reports which tier's chain reached it."""

    def __init__(self, name: str):
        self.name = name
        self.calls: list[str] = []

    async def complete(
        self, model: str, request: ChatCompletionRequest, timeout: float
    ) -> ProviderResult:
        self.calls.append(model)
        return ProviderResult(
            content=f"answered by {self.name}",
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            provider_model=model,
        )


@pytest.fixture
def tier_config() -> GatewayConfig:
    """A gateway config declaring one model class per tier, each with a single-provider
    chain named after the tier — so the provider that answers identifies the tier chosen."""
    return GatewayConfig(
        models={
            tier.model_class: ModelClass(
                chain=[ChainStep(provider=tier.name, model=f"m-{tier.name}")]
            )
            for tier in TIER_LADDER
        },
        keys=[],
        pricing={tier.name: ProviderPrice() for tier in TIER_LADDER},
        providers={
            tier.name: ProviderSettings(
                timeout_s=5.0,
                breaker=BreakerSettings(fail_threshold=5, window_s=30, cooldown_s=15),
            )
            for tier in TIER_LADDER
        },
        retry=RetrySettings(max_attempts=1, base_delay_s=0.0, max_delay_s=0.0),
    )


@pytest.fixture
def tier_providers() -> dict[str, FakeProvider]:
    return {tier.name: FakeProvider(tier.name) for tier in TIER_LADDER}


@pytest.fixture
def chat_request() -> ChatCompletionRequest:
    from gateway.schemas import ChatMessage

    return ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content="hi")])
