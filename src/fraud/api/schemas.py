"""Step 4.2: request and response schemas. Pydantic rejects bad input with HTTP 422
before any model code runs (e.g. a negative amount, an unknown category, a typo'd field).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, field_validator, model_validator

# The 14 categories in the training data (docs/data_card.md). An unknown category is
# rejected: the model has never seen it, so its score would be unreliable.
Category = Literal[
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]
Decision = Literal["approve", "review", "block"]
FeedbackSource = Literal["analyst", "chargeback"]

MAX_BATCH_SIZE = 1000


class Transaction(BaseModel):
    """One card transaction to score."""

    model_config = ConfigDict(
        extra="forbid",  # a misspelt field is an error, not silently ignored
        json_schema_extra={
            "examples": [
                {
                    "cc_num": "4532015112830366",
                    "trans_time": "2021-01-05T23:41:00",
                    "amount": 912.35,
                    "merchant": "Example Store",
                    "category": "shopping_net",
                    "lat": 40.71,
                    "long": -74.0,
                    "merch_lat": 40.9,
                    "merch_long": -73.6,
                    "dob": "1975-04-12",
                }
            ]
        },
    )

    # 11-19 digits: the dataset contains 11-digit card numbers (ISO/IEC 7812 allows up
    # to 19). Never logged or stored; only its keyed hash is.
    cc_num: str = Field(min_length=11, max_length=19, pattern=r"^\d+$")
    # Cardholder local time without a time zone, as in the training data: the model's
    # hour and is_night features depend on local time.
    trans_time: NaiveDatetime
    amount: float = Field(gt=0, le=1_000_000)
    merchant: str = Field(min_length=1, max_length=200)
    category: Category
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)
    dob: date

    @field_validator("amount")
    @classmethod
    def _round_to_cents(cls, v: float) -> float:
        # Stored as NUMERIC(12,2): rounding here means the model sees exactly the value
        # that later becomes this card's history.
        return round(v, 2)

    @model_validator(mode="after")
    def _dob_is_plausible(self) -> Transaction:
        if not date(1900, 1, 1) <= self.dob < self.trans_time.date():
            raise ValueError("dob must be after 1900-01-01 and before the transaction date")
        return self


class Reason(BaseModel):
    """One feature's push on the score (SHAP value, in log-odds)."""

    feature: str
    value: float | int | str | None = Field(description="The feature's value for this transaction")
    contribution: float = Field(description="> 0 raises the fraud risk, < 0 lowers it")


class Prediction(BaseModel):
    prediction_id: uuid.UUID = Field(description="Use this ID to send feedback later")
    request_id: str
    score: float = Field(
        ge=0, le=1, description="Risk score for ranking. Not a calibrated probability."
    )
    decision: Decision
    threshold: float = Field(description="Review at or above this score")
    block_threshold: float = Field(description="Block at or above this score")
    model_name: str
    model_version: str
    top_features: list[Reason]
    base_value: float = Field(
        description="Model's average output (log-odds): where the explanation starts"
    )
    log_odds: float = Field(
        description="This transaction's model output (log-odds) = base_value + all contributions"
    )
    history_available: bool = Field(
        description="False if card history could not be read (scored as a new card)"
    )
    latency_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_fraud: bool
    source: FeedbackSource = "analyst"


class FeedbackResponse(BaseModel):
    prediction_id: uuid.UUID
    is_fraud: bool
    source: FeedbackSource
    labelled_at: datetime


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    block_threshold: float


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None
    details: list[dict] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# --- Phase 5: read endpoints for the dashboard -----------------------------------------


class PredictionRecord(BaseModel):
    """A stored prediction with its transaction (never the card number) and its label."""

    prediction_id: uuid.UUID
    created_at: datetime
    score: float
    decision: Decision
    model_version: str
    top_features: list[Reason]
    trans_time: datetime
    amount: float
    merchant: str
    category: str
    label: bool | None = Field(description="True = fraud, False = legit, None = not labelled")


class PredictionList(BaseModel):
    count: int
    predictions: list[PredictionRecord]


class DailyStats(BaseModel):
    date: str
    count: int
    approve: int
    review: int
    block: int
    p95_latency_ms: float | None


class HistogramBin(BaseModel):
    bin_start: float
    bin_end: float
    count: int


class LatencyStats(BaseModel):
    p50: float | None
    p95: float | None
    p99: float | None
    target_p95: float


class LabelStats(BaseModel):
    labelled: int
    confirmed_fraud: int
    flagged_labelled: int
    flagged_precision: float | None = Field(
        description="Fraud share among LABELLED review/block predictions (biased sample)"
    )


class MonitoringSummary(BaseModel):
    since: datetime
    until: datetime
    total: int
    decisions: dict[str, int]
    review_rate: float | None
    block_rate: float | None
    no_history_share: float | None = Field(description="Scored without card history")
    latency_ms: LatencyStats
    daily: list[DailyStats]
    score_histogram: list[HistogramBin]
    labels: LabelStats
    drift: dict | None = Field(
        description="Key numbers of the latest drift report (Phase 9); null if none yet"
    )


class MonitoringReportOut(BaseModel):
    """The latest result of a batch monitoring job (drift or performance)."""

    kind: Literal["drift", "performance", "shadow"]
    created_at: datetime
    window_start: datetime
    window_end: datetime
    model_version: str | None
    status: Literal["ok", "alert", "insufficient_data"]
    summary: dict
