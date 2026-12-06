"""Fraud analyst dashboard (Phase 5). Start it with:

    streamlit run src/fraud/dashboard/Home.py

The API must be running; the dashboard reaches data only through it.
"""

import streamlit as st

from fraud.dashboard.client import ApiError, get_client
from fraud.dashboard.ui import show_api_error

st.set_page_config(page_title="Fraud Risk Dashboard", page_icon="🛡️", layout="wide")
st.title("🛡️ Fraud risk dashboard")
st.caption(
    "Scores come from the fraud-detection API. A score ranks risk; it is not a "
    "calibrated probability. Data is the synthetic Sparkov dataset."
)

client = get_client()
try:
    ready = client.readiness()
    info = client.model_info()
except ApiError as exc:
    show_api_error(exc)

c1, c2, c3, c4 = st.columns(4)
c1.metric("API", "ready" if ready["status"] == "ready" else "NOT READY")
c2.metric("Model", f"{info['model_name']} v{info['model_version']}")
c3.metric("Review at score ≥", f"{info['threshold']:.3f}")
c4.metric("Block at score ≥", f"{info['block_threshold']:.2f}")
if ready["status"] != "ready":
    st.warning(f"Readiness checks: {ready['checks']}")

st.markdown(
    """
**Pages**
- **Score**: score one transaction and see *why*: a gauge plus a SHAP waterfall.
- **Review queue**: transactions waiting for an analyst; mark each as fraud or legit.
- **Monitoring**: volume, decisions, score distribution, latency and labels.

**Decisions**: 🟢 approve below the review threshold, 🟠 review in between, 🔴 block
at or above the block threshold (a business policy setting).
"""
)
