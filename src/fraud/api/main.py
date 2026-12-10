"""Step 4.1: the FastAPI application.

Run locally (Postgres up, migrations applied, .env filled in):

    uvicorn fraud.api.main:create_app --factory --port 8000

then open http://127.0.0.1:8000/docs for the interactive Swagger UI.

`create_app` is a factory (not a module-level `app`) so tests can pass their own
settings and a small test model instead of the real MLflow champion.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fraud.api import metrics
from fraud.api.errors import install_exception_handlers
from fraud.api.observability import RequestContextMiddleware, configure_logging
from fraud.api.routers import feedback, health, monitoring, predict, reports
from fraud.api.schemas import ErrorResponse
from fraud.db.session import make_engine, make_session_factory
from fraud.serving.model import ModelBundle, load_champion
from fraud.settings import Settings, get_settings

logger = logging.getLogger("fraud.api")

ModelLoader = Callable[[Settings], ModelBundle]


def create_app(
    settings: Settings | None = None, model_loader: ModelLoader = load_champion
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        engine = make_engine(settings.database_url, settings.db_statement_timeout_ms)
        app.state.session_factory = make_session_factory(engine)
        app.state.report_collector = metrics.ReportCollector(app.state.session_factory)
        # Load the model ONCE at startup, not per request. If loading fails the
        # process stays alive but /health/ready reports not ready, so no traffic
        # is routed here until the problem is fixed.
        try:
            app.state.bundle = model_loader(settings)
        except Exception:
            logger.exception("model_load_failed")
            app.state.bundle = None
        metrics.set_model(app.state.bundle.version if app.state.bundle else None)
        yield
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
    app.add_middleware(RequestContextMiddleware)
    install_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(predict.router, prefix="/v1")
    app.include_router(feedback.router, prefix="/v1")
    app.include_router(reports.router, prefix="/v1")
    app.include_router(monitoring.router)
    return app
