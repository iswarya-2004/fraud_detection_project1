"""Step 2.2: stateless row-level features, wrapped as a scikit-learn transformer.

"Stateless" means each feature is computed from one row alone, so there is nothing to
learn in ``fit``. That makes the transformer safe to use identically in training and in
the API (no training/serving skew).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fraud.data.validate import TIME_COL

EARTH_RADIUS_KM = 6371.0088
# Night window from EDA Q3 (docs/eda.md): fraud rate is ~15-25x higher from 22:00 to 03:59.
NIGHT_START_HOUR = 22
NIGHT_END_HOUR = 4

INPUT_COLUMNS = [TIME_COL, "dob", "amt", "lat", "long", "merch_lat", "merch_long"]
ROW_FEATURES = ["hour", "day_of_week", "is_night", "age", "distance_km", "amt_log"]


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in km between two sets of points (degrees)."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(a, dtype=float)) for a in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with ROW_FEATURES added."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"FeatureBuilder input is missing columns: {missing}")

    out = df.copy()
    t = pd.to_datetime(out[TIME_COL])
    out["hour"] = t.dt.hour
    out["day_of_week"] = t.dt.day_of_week  # Monday = 0
    out["is_night"] = ((out["hour"] >= NIGHT_START_HOUR) | (out["hour"] < NIGHT_END_HOUR)).astype(
        "int64"
    )
    # Age at the moment of the transaction, not "today", so it uses no future information.
    out["age"] = (t - pd.to_datetime(out["dob"])).dt.days / 365.25
    out["distance_km"] = haversine_km(out["lat"], out["long"], out["merch_lat"], out["merch_long"])
    out["amt_log"] = np.log1p(out["amt"])
    return out


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds stateless row-level features. ``fit`` learns nothing (it is stateless)."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FeatureBuilder:
        # Only the input column names are recorded (needed for get_feature_names_out);
        # no statistics are learned from the data.
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_row_features(X)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        names = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(names + [f for f in ROW_FEATURES if f not in names], dtype=object)
