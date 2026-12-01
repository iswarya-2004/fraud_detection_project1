import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from fraud.training.cv import time_series_cv
from fraud.training.models import build_model_pipeline, pos_weight_for

SMALL = {
    "rf": {"n_estimators": 20},
    "xgb": {"n_estimators": 30},
    "lgbm": {"n_estimators": 30, "min_child_samples": 5},
}


@pytest.mark.parametrize("name", ["dummy", "logreg", "rf", "xgb", "lgbm"])
def test_every_model_fits_and_predicts_probabilities(processed_xy, name: str) -> None:
    X, y = processed_xy
    pipe = build_model_pipeline(name, params=SMALL.get(name), pos_weight=pos_weight_for(y))
    pipe.fit(X.iloc[:400], y.iloc[:400])
    proba = pipe.predict_proba(X.iloc[400:])[:, 1]
    assert proba.shape == (200,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_real_models_beat_the_dummy_baseline(processed_xy) -> None:
    X, y = processed_xy
    scores = {}
    for name in ["dummy", "lgbm"]:
        pipe = build_model_pipeline(name, params=SMALL.get(name))
        pipe.fit(X.iloc[:400], y.iloc[:400])
        scores[name] = average_precision_score(y.iloc[400:], pipe.predict_proba(X.iloc[400:])[:, 1])
    assert scores["dummy"] == pytest.approx(y.iloc[400:].mean(), abs=0.02)
    assert scores["lgbm"] > scores["dummy"] + 0.3


@pytest.mark.parametrize("imbalance", ["smote", "undersample"])
def test_resampling_only_happens_during_fit(processed_xy, imbalance: str) -> None:
    X, y = processed_xy
    # Resamplers target 10% fraud, so the input must be rarer than that (real data: 0.58%).
    keep = (y == 0) | (np.arange(len(y)) % 4 == 0)
    X, y = X[keep], y[keep]
    assert y.mean() < 0.1
    pipe = build_model_pipeline("logreg", imbalance=imbalance)
    pipe.fit(X, y)
    # predict_proba returns exactly one score per input row: nothing was resampled.
    assert len(pipe.predict_proba(X)) == len(X)
    assert "sampler" in pipe.named_steps


def test_xgb_weights_require_pos_weight(processed_xy) -> None:
    with pytest.raises(ValueError, match="pos_weight"):
        build_model_pipeline("xgb", imbalance="weights")


def test_pos_weight() -> None:
    assert pos_weight_for(pd.Series([0, 0, 0, 1])) == 3.0


def test_time_series_cv_scores_each_fold(processed_xy) -> None:
    X, y = processed_xy
    seen = []
    scores = time_series_cv(
        build_model_pipeline("logreg"), X, y, n_splits=3, on_fold=lambda i, s: seen.append(i)
    )
    assert scores.shape == (3,)
    assert seen == [0, 1, 2]
    assert np.all((scores >= 0) & (scores <= 1))


def test_time_series_cv_rejects_unsorted_data(processed_xy) -> None:
    X, y = processed_xy
    shuffled = X.sample(frac=1, random_state=0)
    with pytest.raises(ValueError, match="sorted by time"):
        time_series_cv(build_model_pipeline("logreg"), shuffled, y.loc[shuffled.index])
