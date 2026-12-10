"""Shared FastAPI dependencies: API-key auth, the loaded model, the database."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session, sessionmaker

from fraud.api.breaker import CircuitBreaker
from fraud.serving.model import ModelBundle
from fraud.settings import Settings

# auto_error=False so that a missing key gets our own 401 error body.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(request: Request, key: Annotated[str | None, Security(api_key_header)]) -> None:
    """Accept the request only if X-API-Key matches a configured key.

    secrets.compare_digest takes the same time whether the first or the last character
    differs, so an attacker cannot guess a key character by character from timings.
    Every configured key is compared (no early exit) for the same reason.
    """
    valid_keys = get_settings(request).api_key_list
    supplied = (key or "").encode()
    matches = [secrets.compare_digest(supplied, k.encode()) for k in valid_keys]
    if not key or not any(matches):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "APIKey"},
        )


def get_bundle(request: Request) -> ModelBundle:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return bundle


def get_shadow_bundle(request: Request) -> ModelBundle | None:
    """Phase 10: the shadow (challenger) model, or None when shadow mode is off."""
    return getattr(request.app.state, "shadow_bundle", None)


def get_breaker(request: Request) -> CircuitBreaker | None:
    """Phase 10: skip the database for a few seconds after it failed (fraud.api.breaker)."""
    return getattr(request.app.state, "db_breaker", None)


def get_session_factory(request: Request) -> sessionmaker[Session]:
    return request.app.state.session_factory


# Type aliases: `bundle: BundleDep` in a route means "FastAPI, call get_bundle for me".
SettingsDep = Annotated[Settings, Depends(get_settings)]
BundleDep = Annotated[ModelBundle, Depends(get_bundle)]
ShadowDep = Annotated[ModelBundle | None, Depends(get_shadow_bundle)]
BreakerDep = Annotated[CircuitBreaker | None, Depends(get_breaker)]
SessionFactoryDep = Annotated[sessionmaker[Session], Depends(get_session_factory)]
