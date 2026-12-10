"""Plotly figures for the dashboard. Pure functions of API responses (easy to test)."""

from __future__ import annotations

import math

import plotly.graph_objects as go

DECISION_COLORS = {"approve": "#2e7d32", "review": "#f59e0b", "block": "#c62828"}
RAISES_RISK = "#c62828"
LOWERS_RISK = "#1565c0"

# What analysts see instead of column names.
FEATURE_LABELS = {
    "amt": "Amount ($)",
    "amt_sum_24h": "Card spend, last 24 h ($)",
    "txn_count_24h": "Card transactions, last 24 h",
    "txn_count_1h": "Card transactions, last 1 h",
    "amt_to_card_mean_ratio": "Amount ÷ card's usual amount",
    "hours_since_prev_txn": "Hours since card's previous transaction",
    "is_night": "Night time (22:00–03:59)",
    "hour": "Hour of day",
    "age": "Cardholder age",
    "category": "Merchant category",
    "distance_km": "Distance to merchant (km)",
    "day_of_week": "Day of week",
}


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def describe_value(feature: str, value) -> str:
    if value is None:
        return "none (first transaction)" if feature == "hours_since_prev_txn" else "missing"
    if feature == "is_night":
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def score_gauge(score: float, threshold: float, block_threshold: float) -> go.Figure:
    """Score on a 0-1 dial, with the approve / review / block bands behind it."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".3f"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "#263238", "thickness": 0.3},
                "steps": [
                    {"range": [0, threshold], "color": "#c8e6c9"},
                    {"range": [threshold, block_threshold], "color": "#ffe0b2"},
                    {"range": [block_threshold, 1], "color": "#ffcdd2"},
                ],
            },
        )
    )
    fig.update_layout(height=230, margin={"t": 20, "b": 10, "l": 30, "r": 30})
    return fig


def waterfall_steps(prediction: dict) -> list[tuple[str, float]]:
    """(label, contribution) bars: the top features, then "all other features".

    SHAP is additive: base_value + all contributions = log_odds. The last bar is the
    remainder, so the chart ends exactly at the model's output.
    """
    steps = [
        (f"{label(r['feature'])} = {describe_value(r['feature'], r['value'])}", r["contribution"])
        for r in prediction["top_features"]
    ]
    shown = sum(c for _, c in steps)
    other = prediction["log_odds"] - prediction["base_value"] - shown
    steps.append(("All other features", other))
    return steps


def shap_waterfall(prediction: dict) -> go.Figure:
    """From the model's average output to this transaction's output, feature by feature."""
    steps = waterfall_steps(prediction)
    base, final = prediction["base_value"], prediction["log_odds"]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(steps) + ["total"],
            y=["Average transaction"] + [s for s, _ in steps] + ["This transaction"],
            x=[base] + [c for _, c in steps] + [final],
            base=0,
            text=[f"{base:+.2f}"] + [f"{c:+.2f}" for _, c in steps] + [f"{final:+.2f}"],
            textposition="outside",
            increasing={"marker": {"color": RAISES_RISK}},
            decreasing={"marker": {"color": LOWERS_RISK}},
            totals={"marker": {"color": "#455a64"}},
            connector={"line": {"color": "#b0bec5"}},
        )
    )
    fig.update_layout(
        height=110 + 38 * (len(steps) + 2),
        margin={"t": 30, "b": 40, "l": 10, "r": 40},
        yaxis={"autorange": "reversed"},
        xaxis_title=(
            f"Model output in log-odds (average {sigmoid(base):.4f} → "
            f"this transaction {sigmoid(final):.4f} as a score)"
        ),
        showlegend=False,
    )
    return fig


def reasons_bar(top_features: list[dict]) -> go.Figure:
    """Compact horizontal bars for the review queue."""
    names = [
        f"{label(r['feature'])} = {describe_value(r['feature'], r['value'])}" for r in top_features
    ]
    values = [r["contribution"] for r in top_features]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[RAISES_RISK if v > 0 else LOWERS_RISK for v in values],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=60 + 32 * len(values),
        margin={"t": 10, "b": 10, "l": 10, "r": 40},
        yaxis={"autorange": "reversed"},
        xaxis_title="Push on the score (log-odds)",
    )
    return fig


def daily_volume(daily: list[dict]) -> go.Figure:
    fig = go.Figure(
        [
            go.Bar(
                name=d,
                x=[row["date"] for row in daily],
                y=[row[d] for row in daily],
                marker_color=DECISION_COLORS[d],
            )
            for d in ("approve", "review", "block")
        ]
    )
    fig.update_layout(
        barmode="stack", height=300, margin={"t": 10, "b": 10}, yaxis_title="Predictions"
    )
    return fig


def score_histogram(bins: list[dict], threshold: float, block_threshold: float) -> go.Figure:
    """Score distribution on a log scale (almost everything is near 0)."""
    fig = go.Figure(
        go.Bar(
            x=[(b["bin_start"] + b["bin_end"]) / 2 for b in bins],
            y=[b["count"] for b in bins],
            width=[b["bin_end"] - b["bin_start"] for b in bins],
            marker_color="#546e7a",
        )
    )
    for x, name in ((threshold, "review"), (block_threshold, "block")):
        fig.add_vline(
            x=x,
            line_dash="dash",
            line_color=DECISION_COLORS[name],
            annotation_text=f"{name} ≥ {x:.3g}",
        )
    fig.update_layout(
        height=300,
        margin={"t": 30, "b": 10},
        xaxis={"range": [0, 1], "title": "Risk score"},
        yaxis={"type": "log", "title": "Predictions (log scale)"},
    )
    return fig


def latency_trend(daily: list[dict], target_ms: float) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=[row["date"] for row in daily],
            y=[row["p95_latency_ms"] for row in daily],
            mode="lines+markers",
            name="p95",
            line={"color": "#37474f"},
        )
    )
    fig.add_hline(
        y=target_ms,
        line_dash="dash",
        line_color=RAISES_RISK,
        annotation_text=f"target {target_ms:.0f} ms",
    )
    fig.update_layout(height=300, margin={"t": 30, "b": 10}, yaxis_title="p95 latency (ms)")
    return fig


def drift_bars(features: list[dict]) -> go.Figure:
    """Drift statistic per feature, drifted ones in red, each with its threshold."""
    rows = sorted((f for f in features if f["statistic"] is not None), key=lambda f: f["statistic"])
    fig = go.Figure(
        go.Bar(
            x=[f["statistic"] for f in rows],
            y=[label(f["feature"]) for f in rows],
            orientation="h",
            marker_color=[RAISES_RISK if f["drifted"] else "#90a4ae" for f in rows],
            hovertext=[f["method"] for f in rows],
        )
    )
    thresholds = {f["threshold"] for f in rows}
    for t in thresholds:
        fig.add_vline(x=t, line_dash="dash", line_color="#37474f", annotation_text=f"{t}")
    fig.update_layout(
        height=60 + 32 * len(rows),
        margin={"t": 30, "b": 10},
        xaxis_title="drift statistic (0 = same as reference)",
    )
    return fig


def weekly_recall(weeks: list[dict], alert_below: float) -> go.Figure:
    """Recall and precision per mature week; pending weeks are left out."""
    judged = [w for w in weeks if "recall" in w]
    fig = go.Figure()
    for key, color in (("recall", "#2e7d32"), ("precision", "#1565c0")):
        fig.add_trace(
            go.Scatter(
                x=[w["week_start"] for w in judged],
                y=[w[key] for w in judged],
                mode="lines+markers",
                name=key,
                line={"color": color},
            )
        )
    fig.add_hline(
        y=alert_below,
        line_dash="dash",
        line_color=RAISES_RISK,
        annotation_text=f"recall alert < {alert_below:.0%}",
    )
    fig.update_layout(
        height=300, margin={"t": 30, "b": 10}, yaxis={"range": [0, 1.05], "tickformat": ".0%"}
    )
    return fig
