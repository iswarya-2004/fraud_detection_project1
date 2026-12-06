"""Step 5.2: the review queue. Flagged transactions without a label; mark fraud or legit.

Every click sends POST /v1/feedback/{id}. Those labels are what Phase 7 uses to measure
real model performance and to retrain.
"""

import streamlit as st

from fraud.dashboard import charts
from fraud.dashboard.client import ApiError, get_client
from fraud.dashboard.ui import decision_badge, show_api_error

st.set_page_config(page_title="Review queue", page_icon="🗂️", layout="wide")
st.title("🗂️ Review queue")

client = get_client()

f1, f2 = st.columns(2)
decision = f1.selectbox("Decision", ["review", "block"], help="Review = waiting for an analyst")
limit = f2.slider("Show at most", 5, 100, 20, step=5)

if "labelled_message" in st.session_state:
    st.success(st.session_state.pop("labelled_message"))

try:
    queue = client.predictions(decision=decision, unlabelled=True, limit=limit)
except ApiError as exc:
    show_api_error(exc)

if not queue:
    st.info(f"Nothing to label: no unlabelled '{decision}' predictions.")
    st.stop()

st.caption(f"{len(queue)} unlabelled, highest risk first. Labels cannot be changed once sent.")


def send_label(prediction_id: str, is_fraud: bool) -> None:
    try:
        client.feedback(prediction_id, is_fraud)
        verdict = "fraud" if is_fraud else "legit"
        st.session_state["labelled_message"] = f"Marked {prediction_id[:8]}… as {verdict}."
    except ApiError as exc:
        if exc.status == 409:
            st.session_state["labelled_message"] = "Already labelled (by someone else?)."
        else:
            st.session_state["labelled_message"] = f"Could not save the label: {exc}"


for p in queue:
    pid = p["prediction_id"]
    with st.container(border=True):
        head, buttons = st.columns([4, 1])
        with head:
            st.markdown(
                f"{decision_badge(p['decision'])} · score **{p['score']:.4f}** · "
                f"**${p['amount']:,.2f}** · {p['category']} · {p['merchant']}  \n"
                f"Transaction time {p['trans_time'][:16].replace('T', ' ')} · "
                f"model v{p['model_version']} · `{pid[:8]}…`"
            )
            st.plotly_chart(charts.reasons_bar(p["top_features"]), key=f"r-{pid}")
        with buttons:
            st.button(
                "🚩 Fraud",
                key=f"fraud-{pid}",
                on_click=send_label,
                args=(pid, True),
                width="stretch",
            )
            st.button(
                "✅ Legit",
                key=f"legit-{pid}",
                on_click=send_label,
                args=(pid, False),
                width="stretch",
            )
