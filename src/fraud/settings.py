"""Runtime configuration, read from environment variables (and a local .env file).

Secrets (database password, API keys, card-hash salt) never live in code or Git: they
come from the environment. See .env.example for every variable.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from fraud.data.load import PROJECT_ROOT

# Same values as fraud.training.register / tracking (a test checks they match). They are
# repeated here so that reading settings never imports MLflow (slow, and Alembic
# doesn't need it).
MODEL_NAME = "fraud-detector"
CHAMPION_ALIAS = "champion"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


class DatabaseSettings(BaseSettings):
    """Only what database tools need (used by Alembic, which needs no API secrets)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = "postgresql+psycopg://fraud:fraud@127.0.0.1:5433/fraud"
    # Scoring path: a slow history query must not hold up a payment decision.
    db_statement_timeout_ms: int = Field(default=200, gt=0)
    # Dashboard/report reads (review queue, weekly summary) scan many rows and are not on
    # the payment path, so 200 ms would cancel them on a realistic table (Phase 11 fix).
    db_report_timeout_ms: int = Field(default=5000, gt=0)


class Settings(DatabaseSettings):
    """Everything the API needs."""

    # Comma-separated. Empty means every protected request is rejected (fail closed).
    api_keys: SecretStr = SecretStr("")
    card_hash_salt: SecretStr = SecretStr("")

    mlflow_tracking_uri: str = DEFAULT_TRACKING_URI
    model_name: str = MODEL_NAME
    model_alias: str = CHAMPION_ALIAS
    # Business policy, not a model property: auto-block only very confident scores.
    # 0.97 = lowest round threshold with >= 95% precision on the validation set
    # (see docs/api.md). The review threshold comes from the model version's tag.
    block_threshold: float = Field(default=0.97, gt=0, le=1)
    # Phase 10 shadow mode: also score every request with this alias (e.g. "challenger")
    # AFTER the response is sent, and store the result. Empty = off.
    shadow_model_alias: str = ""

    log_level: str = "INFO"
    fallback_log_path: Path = PROJECT_ROOT / "logs" / "predictions_fallback.jsonl"

    @model_validator(mode="after")
    def _salt_is_set(self) -> Settings:
        if not self.card_hash_salt.get_secret_value():
            raise ValueError("CARD_HASH_SALT must be set (see .env.example)")
        return self

    @property
    def api_key_list(self) -> list[str]:
        raw = self.api_keys.get_secret_value()
        return [k.strip() for k in raw.split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
