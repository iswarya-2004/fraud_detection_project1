"""Step 4.1: health endpoints (no API key: orchestrators and load balancers call them).

- /health/live : the process is running. If this fails, restart the container.
- /health/ready: the model is loaded AND the database answers. If this fails, stop
  sending traffic here (but don't restart: it may be loading, or the DB may be down).
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from fraud.db.session import ping

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def live() -> dict:
    return {"status": "alive"}


@router.get("/ready")
def ready(request: Request) -> JSONResponse:
    bundle = request.app.state.bundle
    db_ok = ping(request.app.state.session_factory)
    checks = {
        "model": "ok" if bundle is not None else "not_loaded",
        "database": "ok" if db_ok else "unreachable",
    }
    is_ready = bundle is not None and db_ok
    body = {
        "status": "ready" if is_ready else "not_ready",
        "checks": checks,
        "model_version": bundle.version if bundle is not None else None,
    }
    return JSONResponse(body, status_code=200 if is_ready else 503)
