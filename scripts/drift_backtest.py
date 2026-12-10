"""Step 9.2 evidence: how does the drift check behave on real data?

    python scripts/drift_backtest.py            # -> reports/drift_backtest.json

Offline, with the same code as the weekly job (fraud.monitoring.drift), the champion
model and the reference (python -m fraud.monitoring.reference):

1. NOISE: random windows of held-out validation rows (same period as the reference, so
   nothing really changed). How often does a feature look drifted by chance, per window
   size? This is what MIN_ROWS is based on.
2. BACKTEST: every week of the TEST period (Oct-Dec 2020), never used for training or
   tuning. Would the weekly job have raised a drift alert? And, using the true labels
   (known here, weeks late in production), did the model actually get worse?
3. SENSITIVITY: one test week with deliberately injected changes. Is each one caught?
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.data.load import PROJECT_ROOT
from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.make_dataset import PROCESSED_DIR
from fraud.monitoring.drift import drift_report
from fraud.monitoring.reference import DEFAULT_PATH, DEFAULT_ROWS, SCORE_COL, load_reference
from fraud.serving.model import load_champion
from fraud.settings import CHAMPION_ALIAS, DEFAULT_TRACKING_URI, MODEL_NAME

OUT = PROJECT_ROOT / "reports" / "drift_backtest.json"


def featurize(bundle, frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.reindex(columns=bundle.input_columns)
    out = bundle.pipeline.steps[0][1].transform(X)[bundle.feature_columns]
    out[SCORE_COL] = bundle.pipeline.predict_proba(X)[:, 1]
    out[TIME_COL] = pd.to_datetime(frame[TIME_COL]).to_numpy()
    if LABEL_COL in frame:
        out[LABEL_COL] = frame[LABEL_COL].to_numpy()
    return out.reset_index(drop=True)


def run(ref, meta, cur: pd.DataFrame, previous: float | None = None, min_rows: int = 0) -> dict:
    return drift_report(
        ref[meta["features"]],
        cur[meta["features"]],
        categorical=set(meta["categorical"]),
        reference_scores=ref[SCORE_COL],
        current_scores=cur[SCORE_COL],
        threshold=float(meta["threshold"]),
        previous_flag_rate=previous,
        min_rows=min_rows,
    )


def main() -> None:
    ref, meta = load_reference(DEFAULT_PATH)
    bundle = load_champion(
        SimpleNamespace(
            mlflow_tracking_uri=DEFAULT_TRACKING_URI,
            model_name=MODEL_NAME,
            model_alias=CHAMPION_ALIAS,
            block_threshold=1.0,
        )
    )
    assert bundle.version == meta["model_version"], "rebuild the reference first"
    result: dict = {"reference": meta}

    # 1. Noise: held-out validation rows (the reference used sample(50_000, random_state=0)).
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    held_out = valid.drop(valid.sample(min(DEFAULT_ROWS, len(valid)), random_state=0).index)
    held = featurize(bundle, held_out)
    rng = np.random.default_rng(0)
    noise = []
    for n in (200, 500, 1000, 5000, 20000):
        runs = [
            run(ref, meta, held.sample(n, random_state=int(rng.integers(1e9)))) for _ in range(50)
        ]
        noise.append(
            {
                "window_rows": n,
                "runs": len(runs),
                "share_with_any_drifted_feature": float(
                    np.mean([r["n_drifted"] > 0 for r in runs])
                ),
                "share_with_dataset_drift_alert": float(
                    np.mean([r["dataset_drift"] for r in runs])
                ),
                "max_numeric_statistic": float(
                    max(
                        f["statistic"]
                        for r in runs
                        for f in r["features"]
                        if f["method"] == "wasserstein_normed"
                    )
                ),
                "max_categorical_statistic": float(
                    max(
                        f["statistic"]
                        for r in runs
                        for f in r["features"]
                        if f["method"] == "jensen_shannon"
                    )
                ),
            }
        )
    result["noise"] = noise

    # 2. Backtest: weekly windows over the test period.
    test = featurize(bundle, pd.read_parquet(PROCESSED_DIR / "test.parquet"))
    week = test[TIME_COL].dt.to_period("W-SUN").dt.start_time
    weeks, previous = [], None
    for start, g in test.groupby(week):
        r = run(ref, meta, g, previous)
        flag = g[SCORE_COL] >= meta["threshold"]
        flagged = float(flag.mean())
        fraud = g[LABEL_COL].astype(bool)
        weeks.append(
            {
                "week_start": start.date().isoformat(),
                "rows": len(g),
                "drifted_features": r["drifted_features"],
                "share_drifted": r["share_drifted"],
                "statistics": {f["feature"]: f["statistic"] for f in r["features"]},
                "score_statistic": r["prediction"]["score_statistic"],
                "flag_rate": r["prediction"]["flag_rate"],
                "flag_rate_ratio_prev": r["prediction"]["flag_rate_ratio_prev"],
                "status": r["status"],
                "frauds": int(fraud.sum()),
                # None when the week has no fraud at all (the last week of the data).
                "recall": round(float((flag & fraud).sum() / fraud.sum()), 4)
                if fraud.any()
                else None,
                "precision": round(float((flag & fraud).sum() / flag.sum()), 4)
                if flag.any()
                else None,
                "pr_auc": (
                    round(float(average_precision_score(fraud, g[SCORE_COL])), 4)
                    if fraud.any()
                    else None
                ),
            }
        )
        previous = flagged
    result["reference_flag_rate"] = run(ref, meta, test.head(10))["prediction"][
        "reference_flag_rate"
    ]
    result["test_weeks"] = weeks

    # 3. Sensitivity: injected changes on one full test week.
    base_week = test[week == week.iloc[len(test) // 3]].copy()
    raw_week = pd.read_parquet(PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    raw_week = raw_week[week.to_numpy() == week.iloc[len(test) // 3]]

    def rescored(mutate) -> pd.DataFrame:
        changed = mutate(raw_week.copy())
        return featurize(bundle, changed)

    def amounts(x: float):
        def f(df):
            df["amt"] = df["amt"] * x
            return df

        return f

    def night(df):
        t = pd.to_datetime(df[TIME_COL])
        moved = df.sample(frac=0.3, random_state=0).index
        df.loc[moved, TIME_COL] = (t[moved].dt.normalize() + pd.Timedelta(hours=23)).to_numpy()
        return df

    def one_category(df):
        df.loc[df.sample(frac=0.3, random_state=0).index, "category"] = "shopping_net"
        return df

    cases = {
        "none (real week)": base_week,
        "amounts x1.2 (input only; history features unchanged)": rescored(amounts(1.2)),
        "amounts x1.5 (input only)": rescored(amounts(1.5)),
        "30% of transactions moved to 23:00": rescored(night),
        "30% of transactions relabelled shopping_net": rescored(one_category),
    }
    result["injected"] = [
        {
            "change": name,
            "rows": len(df),
            "drifted_features": (r := run(ref, meta, df))["drifted_features"],
            "share_drifted": r["share_drifted"],
            "score_statistic": r["prediction"]["score_statistic"],
            "flag_rate": r["prediction"]["flag_rate"],
            "status": r["status"],
        }
        for name, df in cases.items()
    ]

    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "reference"}, indent=1)[:12000])


if __name__ == "__main__":
    main()
