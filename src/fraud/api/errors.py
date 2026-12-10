"""Step 4.6: one JSON error shape for every failure.

    {"error": {"code": "...", "message": "...", "request_id": "...", "details": [...]}}

Clients can always parse errors the same way, and the request ID links an error to the
server logs. Stack traces are logged, never returned.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from fraud.api.observability import request_id_var

logger = logging.getLogger("fraud.api.errors")

_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    500: "internal_error",
    503: "service_unavailable",
}


def error_response(
    status: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = {"code": code, "message": message, "request_id": request_id_var.get()}
    if details is not None:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status, headers=headers)


async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = _CODES.get(exc.status_code, "error")
    return error_response(exc.status_code, code, str(exc.detail), headers=exc.headers)


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Pydantic's errors include the rejected input; it may be a card number, so only
    # the location, message and error type are returned.
    details = [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
        for e in exc.errors()
    ]
    # Logged for FraudInputRejected (runbook): WHICH fields fail, never their values.
    # Batch row numbers become "*" so 1,000 bad rows give one short line.
    failed = sorted(
        {
            ".".join("*" if isinstance(part, int) else str(part) for part in d["loc"])
            + f" ({d['type']})"
            for d in details
        }
    )
    logger.info("validation_error", extra={"path": request.url.path, "failed": failed[:20]})
    return error_response(422, "validation_error", "Invalid request", details=details)


def install_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
