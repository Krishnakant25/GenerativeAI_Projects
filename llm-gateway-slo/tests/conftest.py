"""Shared fixtures: an in-memory config and a gateway app wired to mock providers."""

from __future__ import annotations

import time

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from gateway.config import (
    BreakerSettings,
    ChainStep,
    GatewayConfig,
    KeyPolicy,
    ModelClass,
    ProviderPrice,
    ProviderSettings,
    RetrySettings,
    _hash_key,
)
from gateway.main import _configure, app
from gateway.routing import StaticChain
from gateway.service import ChatService
from gateway.tracing import TraceStore
from tests.mock_provider import OK, MockProvider


def make_config(
    retry: RetrySettings | None = None,
    breaker: BreakerSettings | None = None,
) -> GatewayConfig:
    """Build a test config over a fixed primary→secondary→local chain.

    Defaults to ``max_attempts=1`` (no same-provider retry) so simple fallback tests see
    exactly one call per provider; retry tests pass their own ``RetrySettings``.
    """
    retry = retry or RetrySettings(max_attempts=1, base_delay_s=0.0, max_delay_s=0.0)
    breaker = breaker or BreakerSettings(fail_threshold=5, window_s=30, cooldown_s=15)
    provider_names = ("primary", "secondary", "local")
    return GatewayConfig(
        models={
            "chat-default": ModelClass(
                chain=[
                    ChainStep(provider="primary", model="m-primary"),
                    ChainStep(provider="secondary", model="m-secondary"),
                    ChainStep(provider="local", model="m-local"),
                ]
            ),
        },
        keys=[
            KeyPolicy(
                name="local-dev",
                key_hash=_hash_key("dev-key-local"),
                models=["chat-default"],
            )
        ],
        pricing={
            "primary": ProviderPrice(input_per_mtok=1.0, output_per_mtok=2.0),
            "secondary": ProviderPrice(input_per_mtok=0.5, output_per_mtok=1.0),
            "local": ProviderPrice(),
        },
        providers={
            name: ProviderSettings(timeout_s=5.0, breaker=breaker) for name in provider_names
        },
        retry=retry,
    )


@pytest.fixture
def config() -> GatewayConfig:
    return make_config()


@pytest.fixture
async def trace_store(tmp_path) -> TraceStore:
    store = TraceStore(str(tmp_path / "traces.db"))
    await store.start()
    yield store
    await store.stop()


@pytest.fixture
def make_service(config, trace_store):
    """Factory: build a ChatService over a given provider dict. Optionally override the
    config (e.g. to enable retries) and inject a clock for breaker/throttle tests."""

    def _make(
        providers: dict,
        cfg: GatewayConfig | None = None,
        clock=time.monotonic,
        cache=None,
        budget=None,
        rate_limiter=None,
        alerter=None,
    ):
        return ChatService(
            cfg or config,
            providers,
            StaticChain(),
            trace_store,
            clock=clock,
            cache=cache,
            budget=budget,
            rate_limiter=rate_limiter,
            alerter=alerter,
        )

    return _make


@pytest.fixture
async def budget_ledger(tmp_path):
    from gateway.budget import BudgetLedger

    ledger = BudgetLedger(str(tmp_path / "budget.db"))
    await ledger.start()
    yield ledger
    await ledger.stop()


@pytest.fixture
async def client(config, trace_store):
    """An httpx client bound to the FastAPI app, wired to healthy mock providers."""
    providers = {
        "primary": MockProvider("primary", [OK], reply="from-primary"),
        "secondary": MockProvider("secondary", [OK], reply="from-secondary"),
        "local": MockProvider("local", [OK], reply="from-local"),
    }
    _configure(app, config, providers, trace_store)
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            ac._providers = providers  # expose for assertions
            yield ac
    app.state.configured = False
