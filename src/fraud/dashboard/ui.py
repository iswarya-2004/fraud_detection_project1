"""Small Streamlit helpers shared by the pages."""

from __future__ import annotations

import streamlit as st

from fraud.dashboard.client import ApiError


def show_api_error(exc: ApiError) -> None:
    """Explain a failed call in words an analyst can act on, then stop the page."""
    if exc.code == "unreachable":
        st.error(f"{exc} Is the API running? (`uvicorn fraud.api.main:create_app --factory`)")
    elif exc.status == 401:
        st.error("The API rejected the dashboard's key. Set DASHBOARD_API_KEY to one of API_KEYS.")
    elif exc.status == 503:
        st.warning(f"The API is not ready: {exc}")
    else:
        st.error(f"API error: {exc}")
    st.stop()


def decision_badge(decision: str) -> str:
    icon = {"approve": "🟢", "review": "🟠", "block": "🔴"}[decision]
    return f"{icon} **{decision.upper()}**"
