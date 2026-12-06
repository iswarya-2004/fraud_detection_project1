"""Step 6.3: prove the dashboard can reach the API with its own settings and key.

    docker compose exec dashboard python -m fraud.dashboard.selfcheck

Streamlit renders pages over a websocket, so "the dashboard URL returns 200" only proves
the Streamlit server is up. This runs INSIDE the dashboard container, using exactly the
API_URL and DASHBOARD_API_KEY the pages use, so it catches the real failures: wrong
service name, wrong key, API not ready.
"""

from __future__ import annotations

import sys

from fraud.dashboard.client import ApiError, get_client


def main() -> int:
    client = get_client()
    url = client.http.base_url
    try:
        ready = client.readiness()
        if ready.get("status") != "ready":
            print(f"FAIL dashboard -> {url}: API not ready {ready.get('checks')}")
            return 1
        model = client.model_info()  # needs a valid API key, unlike readiness
    except ApiError as exc:
        print(f"FAIL dashboard -> {url}: {exc}")
        return 1
    print(
        f"OK dashboard -> {url}: ready={ready.get('status')} "
        f"model={model['model_name']} v{model['model_version']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
