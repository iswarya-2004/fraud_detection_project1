"""Step 9.1: GET /metrics, the page Prometheus scrapes.

No API key, like /health: Prometheus reaches it inside the Docker network. It is not
published to the internet: Caddy forwards only /v1/*, /health/* and the docs to the API
(deploy/Caddyfile). The page holds counts and timings only, never transaction data.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from fraud.api.metrics import render

router = APIRouter(tags=["monitoring"])


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request) -> Response:
    return Response(render(request.app.state.report_collector), media_type=CONTENT_TYPE_LATEST)
