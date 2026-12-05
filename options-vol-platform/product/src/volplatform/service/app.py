"""HTTP API (FastAPI) over the operation table, plus the static UI.

    GET  /health                     liveness, no auth
    GET  /                           the UI (static; it calls the API like any client)
    GET  /api/v1/operations          every operation with its JSON input schema
    POST /api/v1/ops/{name}          run one; background operations return 202 + a job
    GET  /api/v1/jobs/{id}           poll a job

Auth: with VOLPLATFORM_API_KEYS set, every /api call needs an `X-API-Key` header and the
key's name is the audited actor. Without keys the service is local-only: it accepts only
requests whose Host header is localhost, which also blocks DNS-rebinding attacks from web
pages open in the same browser.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from volplatform import __version__
from volplatform.service.operations import OPERATIONS, OperationError, Platform
from volplatform.service.settings import Settings

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "testserver"}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    platform = Platform(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        platform.close()

    app = FastAPI(title="volplatform", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")  # fmt: skip
    app.state.platform = platform

    def actor(request: Request) -> str:
        if settings.api_keys:
            given = request.headers.get("x-api-key", "")
            for key, name in settings.api_keys.items():
                if hmac.compare_digest(given.encode(), key.encode()):
                    return name
            raise HTTPException(401, "missing or invalid X-API-Key")
        host = request.headers.get("host", "").rsplit(":", 1)[0]
        if host not in LOCAL_HOSTS | set(settings.allowed_hosts):
            raise HTTPException(403, "no API keys configured: this service only accepts localhost")
        return "local"

    @app.exception_handler(OperationError)
    async def op_error(request: Request, e: OperationError):
        return JSONResponse({"detail": str(e)}, status_code=e.status)

    @app.exception_handler(ValidationError)
    async def bad_input(request: Request, e: ValidationError):
        detail = [{"loc": x["loc"], "msg": x["msg"]} for x in e.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def ui():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/operations")
    def operations(who: str = Depends(actor)):
        return [{"name": o.name, "summary": o.summary, "background": o.job, "writes": o.writes,
                 "input_schema": o.schema.model_json_schema()}
                for o in OPERATIONS.values()]  # fmt: skip

    @app.post("/api/v1/ops/{name}")
    def run(name: str, payload: Annotated[dict | None, Body()] = None,
            who: str = Depends(actor)):  # fmt: skip
        payload = payload or {}
        op = OPERATIONS.get(name)
        if op is None:
            raise HTTPException(404, f"unknown operation {name!r}")
        if op.job:
            return JSONResponse(platform.submit(name, payload, who), status_code=202)
        return platform.execute(name, payload, who)

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str, who: str = Depends(actor)):
        j = platform.job(job_id)
        if j is None:
            raise HTTPException(404, "no such job")
        return j

    return app
