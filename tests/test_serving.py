"""Serving logic: card hashing, train/serve feature parity, model contract, decisions."""

import uuid
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from fraud.data.validate import TIME_COL
from fraud.features.velocity import HISTORY_FEATURES
from fraud.serving.features import (
    SUPPLIED_COLUMNS,
    IncomingTransaction,
    add_history_features,
    hash_card,
    history_since,
    request_frame,
)
from fraud.serving.model import (
    ModelContractError,
    make_bundle,
    required_columns,
    score_and_explain,
)


def _txn(card: str, when: datetime, amount: float = 50.0, **kw) -> IncomingTransaction:
    fields = dict(
        transaction_id=uuid.uuid4(),
        card_hash=card,
        trans_time=when,
        amount=amount,
        merchant="M",
        category="grocery_pos",
        lat=40.0,
        long=-75.0,
        merch_lat=40.1,
        merch_long=-75.1,
        dob=date(1980, 1, 1),
    )
    fields.update(kw)
    return IncomingTransaction(**fields)


def _history(rows: list[tuple[str, datetime, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cc_num_hash": [r[0] for r in rows],
            "trans_time": [r[1] for r in rows],
            "amount": [r[2] for r in rows],
            "id": [uuid.uuid4() for _ in rows],
        }
    )


def served(txns: list[IncomingTransaction], history: pd.DataFrame) -> pd.DataFrame:
    """Serving features, with history split exactly as the SQL in card_history splits it."""
    since = history_since(txns)
    until = max(t.trans_time for t in txns)
    times = pd.to_datetime(history["trans_time"])
    recent = history[(times >= since) & (times <= until)]
    older = history[times < since]
    prior = older.groupby("cc_num_hash").agg(
        prior_count=("amount", "size"),
        prior_sum=("amount", "sum"),
        prior_last_time=("trans_time", "max"),
    )
    return add_history_features(request_frame(txns), recent, prior)


def test_hash_card_is_keyed_and_stable() -> None:
    h = hash_card("4532015112830366", "salt-a")
    assert h == hash_card("4532015112830366", "salt-a")
    assert h != hash_card("4532015112830366", "salt-b")  # different key, different hash
    assert len(h) == 64 and "4532015112830366" not in h


def test_serving_features_match_training_features(processed_xy) -> None:
    """Leakage rule L9: features built from stored history == features used in training."""
    X, _ = processed_xy
    X = X.assign(card=X["cc_num"].astype(str))
    for i in range(0, len(X), 37):  # a spread of rows, including cards' first ones
        row = X.iloc[i]
        same_card = X[X["card"] == row["card"]]
        earlier = same_card[same_card[TIME_COL] < row[TIME_COL]]
        history = _history(
            list(zip(earlier["card"], earlier[TIME_COL], earlier["amt"], strict=True))
        )
        txn = _txn(row["card"], row[TIME_COL].to_pydatetime(), float(row["amt"]))

        result = served([txn], history).iloc[0]
        for feature in HISTORY_FEATURES:
            np.testing.assert_allclose(result[feature], row[feature], equal_nan=True)


def test_no_history_gives_first_transaction_defaults() -> None:
    out = served([_txn("c", datetime(2021, 1, 1, 12))], _history([]))
    row = out.iloc[0]
    assert row["txn_count_1h"] == 0 and row["txn_count_24h"] == 0 and row["amt_sum_24h"] == 0
    assert row["amt_to_card_mean_ratio"] == 1.0
    assert np.isnan(row["hours_since_prev_txn"])


def test_history_window_and_ratio() -> None:
    t = datetime(2021, 1, 2, 12)
    history = _history(
        [
            ("c", datetime(2021, 1, 1, 0), 100.0),  # > 24 h before: not in the window
            ("c", datetime(2021, 1, 2, 11, 30), 20.0),  # 30 min before
            ("other", datetime(2021, 1, 2, 11, 59), 999.0),  # another card: ignored
        ]
    )
    row = served([_txn("c", t, 120.0)], history).iloc[0]
    assert row["txn_count_1h"] == 1 and row["txn_count_24h"] == 1
    assert row["amt_sum_24h"] == 20.0
    assert row["amt_to_card_mean_ratio"] == pytest.approx(120.0 / 60.0)  # mean of 100 and 20
    assert row["hours_since_prev_txn"] == pytest.approx(0.5)


def test_previous_transaction_older_than_the_window() -> None:
    """Only a summary of old history is loaded; the gap to it must still be exact."""
    history = _history([("c", datetime(2021, 1, 1, 0), 30.0), ("c", datetime(2021, 1, 3), 10.0)])
    row = served([_txn("c", datetime(2021, 1, 6, 0), 40.0)], history).iloc[0]
    assert row["txn_count_24h"] == 0
    assert row["hours_since_prev_txn"] == pytest.approx(72.0)
    assert row["amt_to_card_mean_ratio"] == pytest.approx(40.0 / 20.0)


def test_batch_transactions_of_one_card_see_each_other_in_time_order() -> None:
    first = _txn("c", datetime(2021, 1, 1, 10), 10.0)
    second = _txn("c", datetime(2021, 1, 1, 10, 30), 30.0)
    out = served([second, first], _history([]))  # deliberately not in time order
    assert out["txn_count_1h"].tolist() == [1, 0]  # request order is kept
    assert out["hours_since_prev_txn"].iloc[0] == pytest.approx(0.5)


def test_stored_transaction_at_same_second_counts_as_earlier() -> None:
    t = datetime(2021, 1, 1, 10)
    row = served([_txn("c", t)], _history([("c", t, 5.0)])).iloc[0]
    assert row["txn_count_24h"] == 0  # window [t-24h, t) excludes the same second, as in training
    assert row["hours_since_prev_txn"] == 0.0  # but it is the previous transaction


def test_required_columns_are_supplied_by_serving(fitted_tree_pipeline) -> None:
    required = required_columns(fitted_tree_pipeline)
    assert {"amt", "category", TIME_COL, "dob", "txn_count_24h"} <= required
    assert "gender" not in required  # fitted on it, but never used
    assert required <= SUPPLIED_COLUMNS


def test_make_bundle_rejects_unsuppliable_inputs(fitted_tree_pipeline) -> None:
    with pytest.raises(ModelContractError, match="amt"):
        make_bundle(fitted_tree_pipeline, "m", "1", 0.4, 0.9, SUPPLIED_COLUMNS - {"amt"})


@pytest.mark.parametrize("threshold, block", [(0.9, 0.5), (0.0, 0.5), (0.4, 1.5)])
def test_make_bundle_rejects_bad_thresholds(fitted_tree_pipeline, threshold, block) -> None:
    with pytest.raises(ModelContractError):
        make_bundle(fitted_tree_pipeline, "m", "1", threshold, block)


@pytest.mark.parametrize(
    "score, decision",
    [(0.0, "approve"), (0.399, "approve"), (0.4, "review"), (0.89, "review"), (0.9, "block")],
)
def test_decision_bands(fitted_tree_pipeline, score, decision) -> None:
    bundle = make_bundle(fitted_tree_pipeline, "m", "1", threshold=0.4, block_threshold=0.9)
    assert bundle.decide(score) == decision


def test_score_and_explain_matches_the_pipeline(fitted_tree_pipeline, processed_xy) -> None:
    X, _ = processed_xy
    sample = X.drop(columns=["gender", "city_pop"]).head(25)  # serving cannot supply these
    bundle = make_bundle(fitted_tree_pipeline, "m", "1", 0.4, 0.9)

    scores, reasons, _, _, features = score_and_explain(bundle, sample)

    expected = fitted_tree_pipeline.predict_proba(X.head(25))[:, 1]
    np.testing.assert_allclose(scores, expected)
    assert len(reasons) == 25 and all(len(r) == 5 for r in reasons)
    contributions = [abs(r["contribution"]) for r in reasons[0]]
    assert contributions == sorted(contributions, reverse=True)
    by_feature = {r["feature"]: r["value"] for rs in reasons for r in rs}
    if "category" in by_feature:  # shown as text, not as the encoder's number
        assert isinstance(by_feature["category"], str)
    # Phase 9: every feature the model uses, as served, for the drift job.
    assert len(features) == 25
    assert list(features[0]) == bundle.feature_columns
    assert features[0]["amt"] == pytest.approx(sample["amt"].iloc[0], abs=1e-4)
    assert isinstance(features[0]["category"], str)


def test_reasons_are_fraud_class_contributions(fitted_tree_pipeline, processed_xy) -> None:
    """Same values as the Phase 3 helper, whose values add up to the model's log-odds."""
    from fraud.explain.shap_utils import tree_shap

    X, _ = processed_xy
    bundle = make_bundle(fitted_tree_pipeline, "m", "1", 0.4, 0.9)
    reasons = score_and_explain(bundle, X.head(3)).reasons
    reference = tree_shap(fitted_tree_pipeline, X.head(3))
    for i in range(3):
        ref = dict(zip(reference.feature_names, reference.values[i], strict=True))
        for r in reasons[i]:
            assert r["contribution"] == pytest.approx(ref[r["feature"]], abs=1e-4)


def test_base_value_plus_contributions_equals_model_output(fitted_tree_pipeline, processed_xy):
    """The waterfall chart's guarantee: it ends exactly at the model's own output."""
    from scipy.special import expit

    X, _ = processed_xy
    bundle = make_bundle(fitted_tree_pipeline, "m", "1", 0.4, 0.9)
    result = score_and_explain(bundle, X.head(20))
    model = fitted_tree_pipeline.steps[-1][1]
    from fraud.explain.shap_utils import model_input

    raw = model.predict(model_input(fitted_tree_pipeline, X.head(20)), raw_score=True)
    np.testing.assert_allclose(result.log_odds, raw, atol=1e-6)
    np.testing.assert_allclose(expit(result.log_odds), result.scores, atol=1e-6)
