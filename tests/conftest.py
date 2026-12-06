"""Shared test fixtures. Tests use tiny synthetic data, never the real dataset."""

from __future__ import annotations

import matplotlib

# Headless plotting: the default Tk backend creates GUI objects that later get cleaned up
# on other threads (Streamlit's AppTest), producing "Exception ignored in __del__" noise.
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

CATEGORIES = ["grocery_pos", "misc_net", "gas_transport", "shopping_net"]


def make_processed_xy() -> tuple[pd.DataFrame, pd.Series]:
    """~600 time-sorted processed rows with a learnable fraud signal (big amounts)."""
    from fraud.data.clean import clean
    from fraud.features.velocity import add_velocity

    df = add_velocity(clean(make_raw())).sort_values("trans_date_trans_time")
    df = df.reset_index(drop=True)
    return df.drop(columns="is_fraud"), df["is_fraud"]


def make_raw(n: int = 600, n_cards: int = 29, seed: int = 0) -> pd.DataFrame:
    """Raw Sparkov-shaped rows (timestamps as text, like the CSV files)."""
    rng = np.random.default_rng(seed)
    times = pd.Timestamp("2019-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 60, n)), unit="D")
    is_fraud = (rng.random(n) < 0.12).astype("int64")
    amt = np.where(is_fraud == 1, rng.uniform(300, 1200, n), rng.uniform(1, 150, n)).round(2)
    return pd.DataFrame(
        {
            "trans_date_trans_time": times.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": rng.integers(1, n_cards + 1, n),
            "merchant": "fraud_M",
            "category": rng.choice(CATEGORIES, n),
            "amt": amt,
            "gender": rng.choice(["F", "M"], n),
            "city_pop": rng.integers(100, 100_000, n),
            "lat": rng.uniform(30, 45, n),
            "long": rng.uniform(-110, -80, n),
            "merch_lat": rng.uniform(30, 45, n),
            "merch_long": rng.uniform(-110, -80, n),
            "dob": "1980-05-05",
            "trans_num": [f"t{i}" for i in range(n)],
            "is_fraud": is_fraud,
        }
    )


@pytest.fixture
def processed_xy() -> tuple[pd.DataFrame, pd.Series]:
    return make_processed_xy()


@pytest.fixture(scope="session")
def fitted_tree_pipeline():
    """A small LightGBM pipeline with the champion's structure, trained once per session."""
    from fraud.training.models import build_model_pipeline

    X, y = make_processed_xy()
    pipe = build_model_pipeline("lgbm", params={"n_estimators": 30, "min_child_samples": 5})
    return pipe.fit(X, y)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """A small DataFrame that matches the raw Sparkov schema and passes validation."""
    n = 6
    return pd.DataFrame(
        {
            "trans_date_trans_time": [f"2019-01-0{i + 1} 10:00:00" for i in range(n)],
            "cc_num": [1111, 1111, 2222, 2222, 3333, 3333],
            "merchant": ["fraud_A", "fraud_B", "fraud_A", "fraud_C", "fraud_B", "fraud_C"],
            "category": ["grocery_pos", "misc_net", "gas_transport"] * 2,
            "amt": [10.5, 250.0, 3.2, 999.99, 45.0, 12.0],
            "gender": ["F", "F", "M", "M", "F", "M"],
            "city_pop": [3495, 3495, 149, 149, 4154, 4154],
            "lat": [36.07, 36.07, 48.88, 48.88, 42.18, 42.18],
            "long": [-81.17, -81.17, -118.21, -118.21, -112.26, -112.26],
            "merch_lat": [36.01, 36.5, 49.1, 48.0, 42.0, 43.0],
            "merch_long": [-82.04, -81.0, -118.0, -117.5, -112.0, -111.0],
            "dob": ["1988-03-09"] * 2 + ["1978-06-21"] * 2 + ["1962-01-19"] * 2,
            "trans_num": [f"t{i}" for i in range(n)],
            "is_fraud": [0, 1, 0, 0, 1, 0],
        }
    )


# --- API fixtures (helpers in api_support.py) ------------------------------------------


@pytest.fixture
def bundle(fitted_tree_pipeline):
    from fraud.serving.model import make_bundle

    return make_bundle(fitted_tree_pipeline, "fraud-detector", "7", 0.4, 0.9)


@pytest.fixture
def settings(tmp_path):
    from sqlalchemy import create_engine

    from api_support import make_settings
    from fraud.db.models import Base

    s = make_settings(tmp_path)
    Base.metadata.create_all(create_engine(s.database_url))  # Alembic's job in production
    return s


@pytest.fixture
def client(settings, bundle):
    from fastapi.testclient import TestClient

    from fraud.api.main import create_app

    app = create_app(settings, model_loader=lambda _: bundle)
    with TestClient(app) as c:  # `with` runs the startup (lifespan) code
        yield c
