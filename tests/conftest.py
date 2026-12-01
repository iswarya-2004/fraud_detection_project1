"""Shared test fixtures. Tests use tiny synthetic data, never the real dataset."""

from __future__ import annotations

import pandas as pd
import pytest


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
