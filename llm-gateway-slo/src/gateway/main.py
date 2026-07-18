"""FastAPI application: OpenAI-compatible surface + gateway wiring.

Auth resolves the ``Authorization: Bearer <gateway-key>`` header to a key policy, then
the request path runs in :class:`~gateway.service.ChatService`. Providers, config, routing
strategy, and the trace store are constructed once at startup and held on ``app.state`` so
they can be swapped in tests.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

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
from gateway.schemas import (
    ChatCompletionRequest,
    EmbeddingItem,
    EmbeddingsRequest,
    EmbeddingsResponse,
    Usage,
    error_body,
)
from gateway.service import ChatService, GatewayError
from gateway.spendwatch import SpendWatch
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
        # One embedder serves both the semantic cache and /v1/embeddings.
        embedder = build_embedder(config.cache.embedder, config.cache.model_name)
        alerter = build_alerter(dict(os.environ))
        _configure(
            app,
            config,
            build_default_registry(),
            traces,
            build_cache(config, embedder),
            budget=budget,
            rate_limiter=RateLimiter(),
            alerter=alerter,
            embedder=embedder,
        )
        if config.spendwatch.enabled:
            app.state.spendwatch = SpendWatch(app.state.analytics, alerter, config.spendwatch)
            app.state.spendwatch.start()
    yield
    spendwatch: SpendWatch | None = getattr(app.state, "spendwatch", None)
    if spendwatch is not None:
        await spendwatch.stop()
    traces: TraceStore | None = getattr(app.state, "traces", None)
    if traces is not None:
        await traces.stop()
    budget: BudgetLedger | None = getattr(app.state, "budget", None)
    if budget is not None:
        await budget.stop()
    for provider in getattr(app.state, "providers", {}).values():
        await provider.aclose()


def build_cache(config: GatewayConfig, embedder) -> SemanticCache | None:
    """Construct the semantic cache over a shared embedder, or ``None`` if disabled."""
    if not config.cache.enabled:
        return None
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
    embedder=None,
) -> None:
    app.state.config = config
    app.state.providers = providers
    app.state.traces = traces
    app.state.cache = cache
    app.state.budget = budget
    app.state.rate_limiter = rate_limiter
    app.state.embedder = embedder
    app.state.embedder_name = getattr(embedder, "name", "local/unknown")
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
        headers = None
        if exc.retry_after_s is not None:  # shed under overload: tell the client when to retry
            headers = {"Retry-After": str(max(1, int(exc.retry_after_s)))}
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(str(exc), "gateway_error"),
            headers=headers,
        )
    return result.model_dump()


@app.post("/v1/embeddings")
async def embeddings(
    body: EmbeddingsRequest,
    request: Request,
    policy: KeyPolicy = Depends(resolve_key),  # noqa: B008 (FastAPI dependency pattern)
):
    """OpenAI-compatible embeddings, served by the gateway's local embedder at $0.

    The response reports the embedder actually used (``local/...``) rather than echoing
    the requested model name — honesty over mimicry."""
    embedder = request.app.state.embedder
    if embedder is None:
        raise HTTPException(503, detail=error_body("embeddings not configured", "server_error"))

    limiter = request.app.state.rate_limiter
    rl = policy.rate_limit
    if limiter is not None and rl is not None and not limiter.allow(policy.name, rl):
        raise HTTPException(429, detail=error_body("rate limit exceeded", "rate_limit_error"))

    texts = body.texts()
    if not texts or any(not isinstance(t, str) for t in texts):
        raise HTTPException(
            400,
            detail=error_body(
                "input must be a non-empty string or list of strings", "invalid_request_error"
            ),
        )

    # Encoding is CPU-bound (and torch blocks); keep it off the event loop.
    vectors = await asyncio.to_thread(embedder.embed, texts)
    tokens = sum(max(1, len(t) // 4) for t in texts)  # ~4 chars/token estimate
    return EmbeddingsResponse(
        data=[
            EmbeddingItem(index=i, embedding=vec.tolist()) for i, vec in enumerate(vectors)
        ],
        model=request.app.state.embedder_name,
        usage=Usage(prompt_tokens=tokens, total_tokens=tokens),
    ).model_dump()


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


def _require_admin(request: Request) -> None:
    """Gate by ``X-Admin-Token`` only when ``GATEWAY_ADMIN_TOKEN`` is set (open in local dev)."""
    expected = os.getenv("GATEWAY_ADMIN_TOKEN")
    if expected and request.headers.get("x-admin-token") != expected:
        raise HTTPException(401, detail=error_body("admin token required", "auth_error"))


class CachePurgeRequest(BaseModel):
    group: str | None = None  # a key name to purge that key's entries; None purges everything


@app.post("/admin/cache/purge")
async def admin_cache_purge(body: CachePurgeRequest, request: Request) -> dict:
    """Invalidation groups: purge one key's cache namespace (e.g. after its knowledge base
    changed) or the whole cache. Config stays git-tracked; this only drops derived state."""
    _require_admin(request)
    cache: SemanticCache | None = request.app.state.cache
    if cache is None:
        return {"purged": 0, "group": body.group}
    purged = await cache.purge(body.group)
    return {"purged": purged, "group": body.group}


@app.get("/admin/overview")
async def admin_overview(request: Request) -> dict:
    """Minimal admin view: per-key budget snapshots + a live traffic tail.

    Gated by ``X-Admin-Token`` only when ``GATEWAY_ADMIN_TOKEN`` is set (open in local dev)."""
    _require_admin(request)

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
