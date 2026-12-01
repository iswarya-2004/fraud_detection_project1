"""The history seed command, on SQLite with a tiny processed dataset."""

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from fraud.db import seed as seed_module
from fraud.db.models import Base, Transaction
from fraud.serving.features import hash_card
from fraud.settings import Settings


@pytest.fixture
def seeded_env(tmp_path, monkeypatch, processed_xy):
    X, y = processed_xy
    X.assign(is_fraud=y).to_parquet(tmp_path / "train.parquet")
    url = f"sqlite:///{(tmp_path / 'seed.db').as_posix()}"
    Base.metadata.create_all(create_engine(url))
    settings = Settings(_env_file=None, database_url=url, card_hash_salt="seed-salt")
    monkeypatch.setattr(seed_module, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(seed_module, "get_settings", lambda: settings)
    return url, X


def test_seed_loads_hashed_history_once(seeded_env) -> None:
    url, X = seeded_env
    assert seed_module.seed(["train"], chunk_rows=250) == len(X)

    with Session(create_engine(url)) as s:
        assert s.scalar(select(func.count()).select_from(Transaction)) == len(X)
        card = str(X["cc_num"].iloc[0])
        stored = s.scalars(
            select(Transaction.cc_num_hash).where(
                Transaction.cc_num_hash == hash_card(card, "seed-salt")
            )
        ).all()
    assert len(stored) == (X["cc_num"].astype(str) == card).sum()

    with pytest.raises(SystemExit, match="refusing to seed twice"):
        seed_module.seed(["train"])
