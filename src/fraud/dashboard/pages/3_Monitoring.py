"""Step 5.3: service monitoring. Volume, decisions, score distribution, latency, labels."""

import streamlit as st

from fraud.dashboard import charts
from fraud.dashboard.client import ApiError, get_client
from fraud.dashboard.ui import show_api_error

st.set_page_config(page_title="Monitoring", page_icon="📈", layout="wide")
st.title("📈 Monitoring")

client = get_client()
days = st.select_slider(
    "Window",
    options=[1, 7, 14, 30, 90],
    value=7,
    format_func=lambda d: f"last {d} day{'s' if d > 1 else ''}",
)

try:
    summary = client.monitoring(days)
    info = client.model_info()
except ApiError as exc:
    show_api_error(exc)

if summary["total"] == 0:
    st.info("No predictions in this window yet. Score some transactions first.")
    st.stop()

latency = summary["latency_ms"]
m = st.columns(5)
m[0].metric("Predictions", f"{summary['total']:,}")
m[1].metric("Review rate", f"{summary['review_rate']:.2%}")
m[2].metric("Block rate", f"{summary['block_rate']:.2%}")
m[3].metric(
    "p95 latency",
    f"{latency['p95']:.0f} ms",
    delta=f"{latency['p95'] - latency['target_p95']:+.0f} ms vs target",
    delta_color="inverse",
)
m[4].metric(
    "Scored without history",
    f"{summary['no_history_share']:.1%}",
    help="Card history unavailable (database problem) or brand-new cards",
)

left, right = st.columns(2)
with left:
    st.subheader("Daily volume by decision")
    st.plotly_chart(charts.daily_volume(summary["daily"]))
with right:
    st.subheader("Score distribution")
    st.plotly_chart(
        charts.score_histogram(
            summary["score_histogram"], info["threshold"], info["block_threshold"]
        ),
    )

left, right = st.columns(2)
with left:
    st.subheader("Latency (p95 per day)")
    st.plotly_chart(charts.latency_trend(summary["daily"], latency["target_p95"]))
    st.caption(
        f"Whole window: p50 {latency['p50']:.0f} ms · p99 {latency['p99']:.0f} ms. "
        "Measured inside the API, excluding the network."
    )
with right:
    st.subheader("Labels (feedback)")
    labels = summary["labels"]
    l1, l2, l3 = st.columns(3)
    l1.metric("Labelled", labels["labelled"])
    l2.metric("Confirmed fraud", labels["confirmed_fraud"])
    precision = labels["flagged_precision"]
    l3.metric("Fraud share of labelled flags", "–" if precision is None else f"{precision:.1%}")
    st.caption(
        "Labels arrive late and only for transactions someone chose to label, so this is "
        "not the model's recall or precision. Real performance reports come in Phase 7."
    )

st.subheader("Data drift")
st.info("Weekly drift reports (Evidently) arrive in Phase 7; nothing to show yet.")
