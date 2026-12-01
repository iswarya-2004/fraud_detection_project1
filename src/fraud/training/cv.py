"""Step 3.5: time-series cross-validation on the training period.

    folds:  [train      ][val]
            [train           ][val]
            [train                ][val]   ... (n_splits times)

Each fold trains on the past and validates on the block right after it, never the
reverse. Rows must be sorted by time (``load_xy`` does this). The pipeline is cloned
and refitted per fold, so imputation, scaling and resampling see training folds only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from fraud.data.validate import TIME_COL

N_SPLITS = 5


def time_series_cv(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
    on_fold: Callable[[int, float], None] | None = None,
) -> np.ndarray:
    """Return the PR-AUC of each fold. `on_fold(i, score)` is called after each fold
    (Optuna uses it to prune bad trials early, and may raise to stop)."""
    if not X[TIME_COL].is_monotonic_increasing:
        raise ValueError("X must be sorted by time for TimeSeriesSplit")
    scores = []
    for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X)):
        model = clone(pipeline)
        model.fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[va])[:, 1]
        score = float(average_precision_score(y.iloc[va], proba))
        scores.append(score)
        if on_fold is not None:
            on_fold(i, score)
    return np.asarray(scores)
