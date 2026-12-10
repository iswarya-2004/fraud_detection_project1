"""Step 5.3 + Phase 9: service numbers, plus the weekly drift and performance reports."""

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
    drift = client.latest_report("drift")
    performance = client.latest_report("performance")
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
        "not the model's recall or precision: see the weekly performance report below."
    )

st.divider()
st.header("Weekly reports")
st.caption(
    "Written by the batch jobs (`python -m fraud.monitoring.jobs all`), not live. "
    "Prometheus alerts on the same numbers; see docs/monitoring.md and docs/runbook.md."
)

st.subheader("Data drift: is today's traffic still like the reference?")
if drift is None:
    st.info("No drift report yet. Run `python -m fraud.monitoring.jobs drift`.")
elif drift["status"] == "insufficient_data":
    d = drift["summary"]
    st.info(
        f"Last run ({drift['created_at'][:10]}) found only {d['n_current']:,} transactions "
        f"with stored features in its window (needs {d['min_rows']:,}), so it judged nothing."
    )
else:
    d = drift["summary"]
    p = d["prediction"]
    c = st.columns(4)
    c[0].metric(
        "Features drifted",
        f"{d['n_drifted']} / {d['n_features']}",
        help="Alert when more than 30% of the model's features drifted",
    )
    c[1].metric("Transactions compared", f"{d['n_current']:,}")
    c[2].metric(
        "Flag rate",
        f"{p['flag_rate']:.2%}",
        delta=f"{p['flag_rate'] - p['reference_flag_rate']:+.2%} vs reference",
        delta_color="off",
    )
    ratio = p["flag_rate_ratio_prev"]
    c[3].metric("Flag rate vs previous window", "–" if ratio is None else f"{ratio:.2f}x")
    window = f"{drift['window_start'][:10]} to {drift['window_end'][:10]}"
    if drift["status"] == "alert":
        st.warning(
            f"Drift alert for {window}: {', '.join(d['drifted_features']) or 'flag rate'}. "
            "Drift is a warning, not proof the model got worse: check the performance "
            "report before acting."
        )
    else:
        st.success(f"No drift alert for {window}.")
    if d.get("version_mismatch"):
        st.warning(
            f"The reference was built for model v{d['reference_model_version']}, but "
            f"{d['current_model_versions']} served this window: rebuild the reference."
        )
    st.plotly_chart(charts.drift_bars(d["features"]))

st.subheader("Model performance from delayed labels")
if performance is None:
    st.info("No performance report yet. Run `python -m fraud.monitoring.jobs performance`.")
else:
    s = performance["summary"]
    weeks = s["weeks"]
    if not weeks:
        st.info("No transactions in the report's window.")
    else:
        if any("recall" in w for w in weeks):
            st.plotly_chart(charts.weekly_recall(weeks, s["recall_alert_below"]))
        st.dataframe(
            [
                {
                    "week": w["week_start"],
                    "status": w["status"],
                    "scored": w["scored"],
                    "confirmed fraud": w.get("confirmed_fraud"),
                    "recall": w.get("recall"),
                    "precision": w.get("precision"),
                    "PR-AUC": w.get("pr_auc"),
                    "flagged label coverage": w.get("flagged_label_coverage"),
                }
                for w in weeks
            ],
            hide_index=True,
        )
    st.caption(
        f"A week is judged {s['label_delay_days']} days after it ends (chargebacks take "
        "time). Then approved transactions without a chargeback count as legitimate, and "
        "flagged ones without a label are left out (a blocked payment never gets a "
        f"chargeback). Weeks with fewer than {s['min_frauds']} confirmed frauds are not "
        "judged: too few to measure recall."
    )
