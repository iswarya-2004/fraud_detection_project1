"""Step 4.1: the FastAPI application.

Run locally (Postgres up, migrations applied, .env filled in):

    uvicorn fraud.api.main:create_app --factory --port 8000

then open http://127.0.0.1:8000/docs for the interactive Swagger UI.

`create_app` is a factory (not a module-level `app`) so tests can pass their own
settings and a small test model instead of the real MLflow champion.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fraud.api import metrics
from fraud.api.breaker import CircuitBreaker
from fraud.api.errors import install_exception_handlers
from fraud.api.observability import RequestContextMiddleware, configure_logging
from fraud.api.routers import feedback, health, monitoring, predict, reports
from fraud.api.schemas import ErrorResponse
from fraud.db.session import make_engine, make_session_factory
from fraud.serving.model import ModelBundle, load_champion
from fraud.settings import Settings, get_settings

logger = logging.getLogger("fraud.api")

ModelLoader = Callable[[Settings], ModelBundle]


async def _retry_model_load(
    app: FastAPI, settings: Settings, model_loader: ModelLoader, every_s: float = 30.0
) -> None:
    """Try again every `every_s` until a model loads (e.g. the registry was down)."""
    while app.state.bundle is None:
        await asyncio.sleep(every_s)
        try:
            # in a thread: loading takes seconds and must not block the event loop
            app.state.bundle = await asyncio.to_thread(model_loader, settings)
        except Exception as exc:
            logger.warning("model_load_retry_failed", extra={"error_type": type(exc).__name__})
            continue
        metrics.set_model(app.state.bundle.version)
        logger.info("model_loaded_after_retry", extra={"model_version": app.state.bundle.version})
        if settings.shadow_model_alias and app.state.shadow_bundle is None:
            app.state.shadow_bundle = await asyncio.to_thread(_load_shadow, settings, model_loader)


def _load_shadow(settings: Settings, model_loader: ModelLoader) -> ModelBundle | None:
    """The shadow (challenger) model, or None. A failure here never stops serving."""
    alias = settings.shadow_model_alias
    if not alias or alias == settings.model_alias:
        return None
    try:
        bundle = model_loader(settings.model_copy(update={"model_alias": alias}))
    except Exception:
        logger.exception("shadow_model_load_failed", extra={"alias": alias})
        return None
    logger.info("shadow_model_loaded", extra={"alias": alias, "model_version": bundle.version})
    metrics.SHADOW_INFO.labels(bundle.version).set(1)
    return bundle


def create_app(
    settings: Settings | None = None, model_loader: ModelLoader = load_champion
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        engine = make_engine(settings.database_url, settings.db_statement_timeout_ms)
        app.state.session_factory = make_session_factory(engine)
        app.state.db_breaker = CircuitBreaker(cooldown_s=5.0)
        app.state.report_collector = metrics.ReportCollector(app.state.session_factory)
        # Load the model ONCE at startup, not per request. If loading fails the
        # process stays alive but /health/ready reports not ready, so no traffic
        # is routed here; a background task keeps retrying (Phase 10 game day: before,
        # the API stayed without a model until someone restarted it).
        try:
            app.state.bundle = model_loader(settings)
        except Exception:
            logger.exception("model_load_failed")
            app.state.bundle = None
        metrics.set_model(app.state.bundle.version if app.state.bundle else None)
        app.state.shadow_bundle = _load_shadow(settings, model_loader)
        retry = None
        if app.state.bundle is None:
            retry = asyncio.create_task(_retry_model_load(app, settings, model_loader))
        yield
        if retry is not None:
            retry.cancel()
        engine.dispose()

    app = FastAPI(
        title="Fraud Detection API",
        version="1.0.0",
        description=(
            "Scores card transactions for fraud risk. Send the API key in `X-API-Key`. "
            "Scores rank risk; they are not calibrated probabilities."
        ),
        lifespan=lifespan,
        responses={
            401: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    app.state.settings = settings
    app.state.bundle = None
    app.state.shadow_bundle = None
    app.add_middleware(RequestContextMiddleware)
    install_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(predict.router, prefix="/v1")
    app.include_router(feedback.router, prefix="/v1")
    app.include_router(reports.router, prefix="/v1")
    app.include_router(monitoring.router)
    return app
