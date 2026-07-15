"""FastAPI application: OpenAI-compatible surface + gateway wiring.

Auth resolves the ``Authorization: Bearer <gateway-key>`` header to a key policy, then
the request path runs in :class:`~gateway.service.ChatService`. Providers, config, routing
strategy, and the trace store are constructed once at startup and held on ``app.state`` so
they can be swapped in tests.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from gateway.alerts import build_alerter
from gateway.analytics import Analytics
from gateway.budget import BudgetLedger
from gateway.cache import SemanticCache, build_embedder
from gateway.config import GatewayConfig, KeyPolicy, get_config
from gateway.incidents import load_incidents
from gateway.metrics import render as render_metrics
from gateway.providers import build_default_registry
from gateway.ratelimit import RateLimiter
from gateway.routing import StaticChain
from gateway.schemas import ChatCompletionRequest, error_body
from gateway.service import ChatService, GatewayError
from gateway.statuspage import render as render_status
from gateway.tracing import TraceStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only build the default wiring if a test harness hasn't pre-populated app.state.
    if not getattr(app.state, "configured", False):
        config = get_config()
        traces = TraceStore(os.getenv("GATEWAY_TRACE_DB", "data/traces.db"))
        await traces.start()
        budget = BudgetLedger(os.getenv("GATEWAY_BUDGET_DB", "data/budget.db"))
        await budget.start()
        cache = build_cache(config)
        _configure(
            app,
            config,
            build_default_registry(),
            traces,
            cache,
            budget=budget,
            rate_limiter=RateLimiter(),
            alerter=build_alerter(dict(os.environ)),
        )
    yield
    traces: TraceStore | None = getattr(app.state, "traces", None)
    if traces is not None:
        await traces.stop()
    budget: BudgetLedger | None = getattr(app.state, "budget", None)
    if budget is not None:
        await budget.stop()
    for provider in getattr(app.state, "providers", {}).values():
        await provider.aclose()


def build_cache(config: GatewayConfig) -> SemanticCache | None:
    """Construct the semantic cache from config, or ``None`` if disabled."""
    if not config.cache.enabled:
        return None
    embedder = build_embedder(config.cache.embedder, config.cache.model_name)
    return SemanticCache(
        embedder,
        similarity_threshold=config.cache.similarity_threshold,
        ttl_s=config.cache.ttl_s,
        max_entries=config.cache.max_entries,
    )


def _configure(
    app: FastAPI,
    config: GatewayConfig,
    providers,
    traces,
    cache=None,
    budget=None,
    rate_limiter=None,
    alerter=None,
) -> None:
    app.state.config = config
    app.state.providers = providers
    app.state.traces = traces
    app.state.cache = cache
    app.state.budget = budget
    app.state.analytics = Analytics(traces.db_path) if traces is not None else None
    app.state.service = ChatService(
        config,
        providers,
        StaticChain(),
        traces,
        cache=cache,
        budget=budget,
        rate_limiter=rate_limiter,
        alerter=alerter,
    )
    app.state.configured = True


app = FastAPI(title="llm-gateway-slo", version="0.1.0", lifespan=lifespan)


def resolve_key(
    request: Request, authorization: str | None = Header(default=None)
) -> KeyPolicy:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, detail=error_body("missing bearer token", "auth_error"))
    presented = authorization.split(" ", 1)[1].strip()
    policy = request.app.state.config.resolve_key(presented)
    if policy is None:
        raise HTTPException(401, detail=error_body("invalid API key", "auth_error"))
    return policy


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    policy: KeyPolicy = Depends(resolve_key),  # noqa: B008 (FastAPI dependency pattern)
):
    if body.stream:
        # Streaming (SSE) lands in Phase 1's second half; reject clearly until then.
        raise HTTPException(
            400, detail=error_body("streaming not yet supported", "invalid_request_error")
        )
    if body.model not in policy.models:
        raise HTTPException(
            403,
            detail=error_body(
                f"key '{policy.name}' not permitted to use model '{body.model}'",
                "permission_error",
            ),
        )

    service: ChatService = request.app.state.service
    try:
        result = await service.complete(body, policy=policy)
    except GatewayError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(str(exc), "gateway_error"),
        )
    return result.model_dump()


# -- observability (control plane) -----------------------------------------


def _window_s(request: Request) -> float:
    return request.app.state.config.slo.window_days * 86_400.0


@app.get("/metrics")
async def metrics(request: Request) -> Response:
    """Prometheus text-format exposition over the SLO window."""
    analytics: Analytics = request.app.state.analytics
    service: ChatService = request.app.state.service
    await request.app.state.traces.flush()
    summary = await analytics.summary(_window_s(request))
    body = render_metrics(summary, service.all_breakers())
    return Response(content=body, media_type="text/plain; version=0.0.4")


@app.get("/status", response_class=HTMLResponse)
async def status_page(request: Request) -> str:
    """Public, self-rendered status page. Reads aggregated metrics; safe to serve read-only."""
    config: GatewayConfig = request.app.state.config
    analytics: Analytics = request.app.state.analytics
    await request.app.state.traces.flush()
    summary = await analytics.summary(_window_s(request))
    incidents = load_incidents(os.getenv("GATEWAY_POSTMORTEMS_DIR", "docs/postmortems"))
    return render_status(summary, config.slo, incidents)


@app.get("/admin/overview")
async def admin_overview(request: Request) -> dict:
    """Minimal admin view: per-key budget snapshots + a live traffic tail.

    Gated by ``X-Admin-Token`` only when ``GATEWAY_ADMIN_TOKEN`` is set (open in local dev)."""
    expected = os.getenv("GATEWAY_ADMIN_TOKEN")
    if expected and request.headers.get("x-admin-token") != expected:
        raise HTTPException(401, detail=error_body("admin token required", "auth_error"))

    config: GatewayConfig = request.app.state.config
    budget: BudgetLedger | None = request.app.state.budget
    analytics: Analytics = request.app.state.analytics
    await request.app.state.traces.flush()

    keys = []
    for policy in config.keys:
        entry = {"name": policy.name, "models": policy.models, "cache": policy.cache}
        if budget is not None:
            entry["budget"] = await budget.snapshot(policy.name)
        keys.append(entry)
    return {"keys": keys, "recent_traffic": await analytics.recent(limit=20)}
