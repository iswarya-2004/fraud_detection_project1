import pandas as pd
import pytest

from fraud.data.clean import clean
from fraud.features.pipeline import LINEAR_PLAIN_FEATURES, build_feature_pipeline
from fraud.features.velocity import add_velocity

FORBIDDEN = {"cc_num", "trans_num", "is_fraud", "gender", "merchant", "lat", "long", "dob"}


@pytest.fixture
def processed(raw_df: pd.DataFrame) -> pd.DataFrame:
    return add_velocity(clean(raw_df))


@pytest.mark.parametrize("model_type", ["linear", "tree"])
def test_only_allow_listed_columns_reach_the_model(
    processed: pd.DataFrame, model_type: str
) -> None:
    out = build_feature_pipeline(model_type).fit_transform(processed)
    assert not FORBIDDEN & set(out.columns)
    assert len(out) == len(processed)


def test_tree_output_has_no_nan_and_marks_first_transaction(processed: pd.DataFrame) -> None:
    out = build_feature_pipeline("tree").fit_transform(processed)
    assert out.notna().all().all()  # SMOTE-compatible
    # Each of the 3 cards in the fixture has a first transaction with no previous gap.
    assert (out["hours_since_prev_txn"] == -1).sum() == processed["cc_num"].nunique()


def test_linear_output_is_complete_and_numeric(processed: pd.DataFrame) -> None:
    out = build_feature_pipeline("linear").fit_transform(processed)
    assert out.notna().all().all()  # first-transaction NaNs were imputed
    assert "missingindicator_hours_since_prev_txn" in out.columns
    assert any(c.startswith("category_") for c in out.columns)  # one-hot


def test_scaling_is_learned_from_fit_data_only(processed: pd.DataFrame) -> None:
    train, other = processed.iloc[:3], processed.iloc[3:]
    pipe = build_feature_pipeline("linear").fit(train)
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"][-1]
    hour_idx = LINEAR_PLAIN_FEATURES.index("hour")
    train_hours = train["trans_date_trans_time"].dt.hour
    assert scaler.mean_[hour_idx] == pytest.approx(train_hours.mean())
    pipe.transform(other)  # applies, does not refit
    assert scaler.mean_[hour_idx] == pytest.approx(train_hours.mean())


@pytest.mark.parametrize("model_type", ["linear", "tree"])
def test_unseen_category_does_not_crash(processed: pd.DataFrame, model_type: str) -> None:
    pipe = build_feature_pipeline(model_type).fit(processed)
    new = processed.iloc[[0]].assign(category="brand_new_category")
    out = pipe.transform(new)
    if model_type == "tree":
        assert out["category"].item() == -1
    else:
        assert out.filter(like="category_").sum(axis=1).item() == 0


@pytest.mark.parametrize("model_type", ["linear", "tree"])
def test_drop_removes_features(processed: pd.DataFrame, model_type: str) -> None:
    out = build_feature_pipeline(model_type, drop=["distance_km", "day_of_week"]).fit_transform(
        processed
    )
    assert not {"distance_km", "day_of_week"} & set(out.columns)
    assert "hour" in out.columns


def test_dropping_unknown_feature_fails() -> None:
    with pytest.raises(ValueError, match="unknown features"):
        build_feature_pipeline("tree", drop=["not_a_feature"])


def test_invalid_model_type_rejected() -> None:
    with pytest.raises(ValueError, match="model_type"):
        build_feature_pipeline("svm")  # type: ignore[arg-type]
