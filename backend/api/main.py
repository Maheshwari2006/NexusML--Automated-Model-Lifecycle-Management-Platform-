"""FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..core.config import APP_VERSION, ROOT, Settings
from ..core.context import AppContext
from ..core.errors import NexusError
from .routes import lifecycle, models, monitoring, predict

log = logging.getLogger("nexusml")
FRONTEND_DIST = ROOT / "frontend" / "dist"


def create_app(settings: Settings | None = None, ctx: AppContext | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ctx = ctx or AppContext(settings)
        created = app.state.ctx.bootstrap()
        if created:
            log.info("Trained initial model %s", created["version"])
        yield

    app = FastAPI(title="NexusML", version=APP_VERSION, lifespan=lifespan,
                  description="Employee attrition prediction with automated model lifecycle management.")

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-API-Key"])

    @app.exception_handler(NexusError)
    async def nexus_error(_: Request, exc: NexusError):
        return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "Invalid request.", "code": "validation_error", "errors": errors})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error.", "code": "internal_error"})

    for r in (predict.router, models.router, monitoring.router, lifecycle.router):
        app.include_router(r)

    index = FRONTEND_DIST / "index.html"
    if index.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def dashboard():
            return FileResponse(index)
    else:
        @app.get("/", tags=["system"])
        def root():
            return {"name": "NexusML", "version": APP_VERSION, "docs": "/docs",
                    "dashboard": "not built - run `npm install && npm run build` in frontend/ (or use `npm run dev`)"}

    return app
