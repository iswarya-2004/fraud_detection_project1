"""Step 5.1: score one transaction, then show the score gauge and the SHAP waterfall."""

from datetime import date, datetime, time

import streamlit as st

from fraud.api.schemas import Category
from fraud.dashboard import charts
from fraud.dashboard.client import ApiError, get_client
from fraud.dashboard.ui import decision_badge, show_api_error

st.set_page_config(page_title="Score a transaction", page_icon="🧮", layout="wide")
st.title("🧮 Score a transaction")

CATEGORIES = list(Category.__args__)

with st.form("transaction"):
    left, right = st.columns(2)
    with left:
        cc_num = st.text_input(
            "Card number", value="4532015112830366", help="11–19 digits. Never stored."
        )
        amount = st.number_input("Amount ($)", min_value=0.01, value=912.35, step=10.0)
        category = st.selectbox("Category", CATEGORIES, index=CATEGORIES.index("shopping_net"))
        merchant = st.text_input("Merchant", value="Example Store")
        day = st.date_input("Date", value=date(2021, 1, 5))
        at = st.time_input("Local time", value=time(23, 41))
    with right:
        dob = st.date_input(
            "Cardholder date of birth", value=date(1975, 4, 12), min_value=date(1900, 1, 1)
        )
        lat = st.number_input("Cardholder latitude", -90.0, 90.0, 40.71, format="%.4f")
        long = st.number_input("Cardholder longitude", -180.0, 180.0, -74.0, format="%.4f")
        merch_lat = st.number_input("Merchant latitude", -90.0, 90.0, 40.9, format="%.4f")
        merch_long = st.number_input("Merchant longitude", -180.0, 180.0, -73.6, format="%.4f")
    submitted = st.form_submit_button("Score", type="primary")

if submitted:
    transaction = {
        "cc_num": cc_num.strip(),
        "trans_time": datetime.combine(day, at).isoformat(),
        "amount": amount,
        "merchant": merchant,
        "category": category,
        "lat": lat,
        "long": long,
        "merch_lat": merch_lat,
        "merch_long": merch_long,
        "dob": dob.isoformat(),
    }
    try:
        st.session_state["last_prediction"] = get_client().predict(transaction)
    except ApiError as exc:
        if exc.status == 422:
            problems = "; ".join(f"{d['loc'][-1]}: {d['msg']}" for d in exc.details)
            st.error(f"The API rejected the input: {problems or exc}")
            st.stop()
        show_api_error(exc)

prediction = st.session_state.get("last_prediction")
if prediction:
    st.divider()
    gauge_col, info_col = st.columns([1, 1])
    with gauge_col:
        st.plotly_chart(
            charts.score_gauge(
                prediction["score"], prediction["threshold"], prediction["block_threshold"]
            ),
        )
    with info_col:
        st.markdown(f"### Decision: {decision_badge(prediction['decision'])}")
        st.markdown(
            f"Review at ≥ {prediction['threshold']:.3f} · block at ≥ "
            f"{prediction['block_threshold']:.2f}  \n"
            f"Model {prediction['model_name']} v{prediction['model_version']} · "
            f"{prediction['latency_ms']:.0f} ms"
        )
        st.caption(f"Prediction ID `{prediction['prediction_id']}` (use it to send feedback)")
        if not prediction["history_available"]:
            st.warning("Card history was unavailable: scored as if this were a new card.")

    st.subheader("Why this score?")
    st.caption(
        "Each bar is one feature's SHAP contribution: red raises the risk, blue lowers it. "
        "Bars start at the average transaction and add up exactly to this one's output."
    )
    st.plotly_chart(charts.shap_waterfall(prediction))
