"""Retraining, the promotion gate, and promote/rollback (Phase 10), on synthetic data."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import make_raw
from fraud.data.clean import clean
from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.velocity import add_velocity
from fraud.training import promote as pr
from fraud.training.retrain import Windows, card_bootstrap, gate, run

RULES = {"min_pr_auc_gain_ci_low": 0.0, "max_recall_drop": 0.02, "flag_rate_ratio": [0.5, 2.0]}
RECIPE = {
    "model": "lgbm",
    "imbalance": "weights",
    "drop": [],
    "params": {"n_estimators": 30, "min_child_samples": 5},
}


def test_windows_are_back_to_back_and_end_at_cutoff() -> None:
    w = Windows.ending_at("2020-12-31", train_months=12, threshold_weeks=4, holdout_weeks=6)
    assert w.cutoff == pd.Timestamp("2021-01-01")  # the cutoff day itself is included
    assert w.holdout_start == pd.Timestamp("2020-11-20")
    assert w.threshold_start == pd.Timestamp("2020-10-23")
    assert w.train_start == pd.Timestamp("2019-10-23")
    df = pd.DataFrame({TIME_COL: pd.date_range("2019-01-01", "2021-06-01", freq="h")})
    parts = w.slice(df)
    assert sum(len(p) for p in parts.values()) == len(
        df[(df[TIME_COL] >= w.train_start) & (df[TIME_COL] < w.cutoff)]
    )  # no row lost, none counted twice
    assert parts["train"][TIME_COL].max() < parts["threshold"][TIME_COL].min()
    assert parts["threshold"][TIME_COL].max() < parts["holdout"][TIME_COL].min()


def test_bootstrap_of_identical_models_is_exactly_zero() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = rng.random(2000) + y
    cards = rng.integers(0, 100, 2000)
    b = card_bootstrap(y, cards, s, s, n=50)
    assert b["mean_gain"] == 0 and b["ci90"] == [0.0, 0.0]


def test_bootstrap_sees_a_clearly_better_model() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    weak, strong = rng.random(5000) + 0.3 * y, rng.random(5000) + 2.0 * y
    b = card_bootstrap(y, rng.integers(0, 300, 5000), weak, strong, n=100)
    assert b["ci90"][0] > 0.2 and b["share_challenger_better"] == 1.0


def _metrics(**kw) -> dict:
    return {"cost": 100.0, "recall": 0.9, "flag_rate": 0.01, **kw}


@pytest.mark.parametrize(
    ("challenger", "ci_low", "failed"),
    [
        (_metrics(), 0.001, []),
        (_metrics(), -0.001, [0]),  # gain not proven
        (_metrics(cost=101.0), 0.01, [1]),  # costs more
        (_metrics(recall=0.87), 0.01, [2]),  # recall dropped by 0.03
        (_metrics(flag_rate=0.025), 0.01, [3]),  # 2.5x the analyst workload
        (_metrics(flag_rate=0.004), 0.01, [3]),  # suspiciously quiet
    ],
)
def test_gate_rules(challenger: dict, ci_low: float, failed: list[int]) -> None:
    passed, checks = gate(_metrics(), challenger, {"ci90": [ci_low, 0.05]}, RULES)
    assert passed is (not failed)
    assert [i for i, c in enumerate(checks) if not c["passed"]] == failed


class _Random:
    """A 'champion' that has learned nothing."""

    def predict_proba(self, X):
        p = np.random.default_rng(0).random(len(X))
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="module")
def labelled() -> pd.DataFrame:
    df = add_velocity(clean(make_raw(n=3000, n_cards=60)))
    return df.sort_values(TIME_COL).reset_index(drop=True)


def test_run_trains_challenger_and_gate_beats_a_useless_champion(labelled) -> None:
    w = Windows.ending_at("2019-02-28", train_months=1, threshold_weeks=1, holdout_weeks=2)
    # threshold 0.88: the useless champion flags ~12% of rows, like the real fraud share,
    # so only model quality differs (at 0.5 it would flag half and fail the workload rule)
    challenger, report = run(labelled, w, RECIPE, RULES, _Random(), 0.88, bootstrap_rounds=50)
    assert report["rows"]["holdout"] > 0 and report["frauds"]["holdout"] > 0
    assert report["challenger"]["pr_auc"] > report["champion"]["pr_auc"]
    assert report["gate"]["passed"] is True
    assert 0 < report["challenger"]["threshold"] < 1
    assert hasattr(challenger, "predict_proba")
    _, noisy = run(labelled, w, RECIPE, RULES, _Random(), 0.5, bootstrap_rounds=20)
    workload = noisy["gate"]["checks"][3]
    assert noisy["gate"]["passed"] is False and workload["passed"] is False


def test_run_refuses_a_window_without_fraud(labelled) -> None:
    no_fraud = labelled.assign(**{LABEL_COL: 0})
    w = Windows.ending_at("2019-02-28", train_months=1, threshold_weeks=1, holdout_weeks=2)
    with pytest.raises(ValueError, match="No fraud"):
        run(no_fraud, w, RECIPE, RULES, _Random(), 0.5)


# ---------- promote / rollback, against an in-memory registry ----------


class FakeRegistry:
    def __init__(self, gates: dict[str, str]) -> None:
        self.aliases: dict[str, str] = {}
        self.tags = {v: ({"gate": g} if g else {}) for v, g in gates.items()}

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise KeyError(alias)
        # int on purpose: MLflow's SQL store returns ints (its HTTP server returns str)
        return SimpleNamespace(version=int(self.aliases[alias]))

    def get_model_version(self, name, version):
        return SimpleNamespace(version=version, tags=self.tags[version])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name, alias):
        del self.aliases[alias]

    def set_model_version_tag(self, name, version, key, value):
        self.tags[version][key] = value


def test_promote_moves_aliases_and_keeps_the_old_champion() -> None:
    reg = FakeRegistry({"1": "", "2": "pass"})
    reg.aliases = {"champion": "1", "challenger": "2"}
    assert pr.promote(reg, "m", "2", "better on holdout") == {"champion": "2", "previous": "1"}
    assert pr.status(reg, "m") == {"champion": "2", "previous": "1", "challenger": None}
    assert reg.tags["2"]["promoted_reason"] == "better on holdout"
    with pytest.raises(SystemExit, match="already the champion"):
        pr.promote(reg, "m", "2", "again")
    assert "retired_at" in reg.tags["1"]


def test_promote_refuses_failed_or_unchecked_gate_unless_forced() -> None:
    reg = FakeRegistry({"1": "", "2": "fail", "3": ""})
    reg.aliases = {"champion": "1"}
    for v in ("2", "3"):
        with pytest.raises(SystemExit, match="refusing"):
            pr.promote(reg, "m", v, "why")
    assert reg.aliases["champion"] == "1"  # nothing moved
    pr.promote(reg, "m", "2", "hotfix", force=True)
    assert reg.tags["2"]["promoted_reason"] == "hotfix [FORCED]"


def test_rollback_swaps_and_twice_is_a_no_op() -> None:
    reg = FakeRegistry({"1": "pass", "2": "pass"})
    reg.aliases = {"champion": "1"}
    pr.promote(reg, "m", "2", "r")
    pr.rollback(reg, "m", "recall alert")
    assert pr.status(reg, "m")["champion"] == "1" and reg.aliases["previous"] == "2"
    pr.rollback(reg, "m", "undo")
    assert reg.aliases == {"champion": "2", "previous": "1"}


def test_rollback_without_previous_fails() -> None:
    reg = FakeRegistry({"1": "pass"})
    reg.aliases = {"champion": "1"}
    with pytest.raises(SystemExit, match="nothing to roll back"):
        pr.rollback(reg, "m", "r")
