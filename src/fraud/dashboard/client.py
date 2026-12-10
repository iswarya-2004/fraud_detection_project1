"""The dashboard's only way to reach data: the API, with the dashboard's own API key.

The dashboard never opens the database. Every rule the API enforces (auth, validation,
card numbers never returned) therefore also protects the dashboard, and the API can
change its storage without breaking the UI.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import httpx
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from fraud.data.load import PROJECT_ROOT


class DashboardSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    api_url: str = "http://127.0.0.1:8000"
    # Its own key (one of the API's API_KEYS), so it can be revoked on its own.
    dashboard_api_key: SecretStr = SecretStr("")
    api_timeout_s: float = 10.0


class ApiError(Exception):
    """An API call failed. `code` follows the API's error body ("unreachable" if no answer)."""

    def __init__(
        self,
        status: int | None,
        code: str,
        message: str,
        request_id: str | None = None,
        details: list[dict] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.request_id = request_id
        self.details = details or []  # per-field problems on a 422

    def __str__(self) -> str:
        ref = f" (request {self.request_id})" if self.request_id else ""
        return f"{self.message}{ref}"


class ApiClient:
    def __init__(self, http: httpx.Client):
        self.http = http

    @classmethod
    def from_settings(cls, settings: DashboardSettings) -> ApiClient:
        return cls(
            httpx.Client(
                base_url=settings.api_url,
                headers={"X-API-Key": settings.dashboard_api_key.get_secret_value()},
                timeout=settings.api_timeout_s,
            )
        )

    def _request(self, method: str, path: str, ok: tuple[int, ...] = (), **kwargs) -> Any:
        try:
            r = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            message = f"Cannot reach the API at {self.http.base_url}"
            raise ApiError(None, "unreachable", message) from exc
        if r.is_error and r.status_code not in ok:
            try:
                err = r.json()["error"]
                raise ApiError(
                    r.status_code,
                    err["code"],
                    err["message"],
                    err.get("request_id"),
                    err.get("details"),
                )
            except (ValueError, KeyError, TypeError):
                raise ApiError(r.status_code, "error", f"HTTP {r.status_code}") from None
        return r.json()

    def readiness(self) -> dict:
        """/health/ready body; a 503 (not ready) is an answer, not an error."""
        return self._request("GET", "/health/ready", ok=(503,))

    def model_info(self) -> dict:
        return self._request("GET", "/v1/model")

    def predict(self, transaction: dict) -> dict:
        return self._request("POST", "/v1/predict", json=transaction)

    def predictions(
        self, decision: str | None = None, unlabelled: bool = False, limit: int = 50
    ) -> list[dict]:
        params: dict[str, Any] = {"unlabelled": unlabelled, "limit": limit}
        if decision:
            params["decision"] = decision
        return self._request("GET", "/v1/predictions", params=params)["predictions"]

    def feedback(self, prediction_id: str, is_fraud: bool, source: str = "analyst") -> dict:
        return self._request(
            "POST", f"/v1/feedback/{prediction_id}", json={"is_fraud": is_fraud, "source": source}
        )

    def monitoring(self, days: int = 7) -> dict:
        return self._request("GET", "/v1/monitoring/summary", params={"days": days})

    def latest_report(self, kind: str) -> dict | None:
        """Latest drift / performance report, or None if the weekly jobs never ran (404)."""
        body = self._request(
            "GET", "/v1/monitoring/reports/latest", ok=(404,), params={"kind": kind}
        )
        return None if "error" in body else body


_override: ApiClient | None = None  # tests put a client wired to a test app here


@lru_cache
def _default_client() -> ApiClient:
    return ApiClient.from_settings(DashboardSettings())


def get_client() -> ApiClient:
    return _override or _default_client()
