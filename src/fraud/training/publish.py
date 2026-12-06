"""Step 6.2: copy the champion model from one MLflow registry to another.

    python -m fraud.training.publish                       # local sqlite -> stack on :5000
    python -m fraud.training.publish --target http://127.0.0.1:5000 --check

Why this exists: the local registry (mlflow.db + mlruns/) stores artifact locations as
Windows paths (file:///D:/...), which mean nothing inside a Linux container. Instead of
copying those files, we LOAD the champion pipeline here and LOG it again into the
containerised registry, which stores it on its own volume and serves it over HTTP.

The copy keeps the threshold tag (the API refuses a model without one) and records where
it came from, then `--check` proves the copy scores exactly like the original.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from fraud.settings import DEFAULT_TRACKING_URI
from fraud.training.register import CHAMPION_ALIAS, MODEL_NAME, log_and_register

DEFAULT_TARGET = "http://127.0.0.1:5000"
EXPERIMENT = "published-models"


def _load(tracking_uri: str, version: str | None = None):
    """Load a model version from a registry; without `version`, the one behind @champion.

    Returns (pipeline, model_version); model_version carries the tags.
    """
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if version is None:
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    else:
        mv = client.get_model_version(MODEL_NAME, version)
    pipeline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    return pipeline, mv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=DEFAULT_TRACKING_URI, help="registry to copy from")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="registry to copy to")
    parser.add_argument("--check", action="store_true", help="verify identical scores after")
    args = parser.parse_args(argv)

    import mlflow

    from fraud.training.data import load_xy

    pipeline, source_mv = _load(args.source)
    if "threshold" not in source_mv.tags:
        print(f"Source version {source_mv.version} has no threshold tag", file=sys.stderr)
        return 1
    threshold = float(source_mv.tags["threshold"])
    X_valid, _ = load_xy("valid")
    print(f"Source: {MODEL_NAME} v{source_mv.version} (threshold {threshold:.6f})")

    mlflow.set_tracking_uri(args.target)
    mlflow.set_experiment(EXPERIMENT)
    copied_tags = {k: v for k, v in source_mv.tags.items() if k != "threshold"}
    with mlflow.start_run(run_name=f"publish-v{source_mv.version}"):
        version = log_and_register(
            pipeline,
            X_valid.head(5),
            threshold,
            tags={**copied_tags, "published_from_version": source_mv.version},
        )
    print(f"Target: {MODEL_NAME} v{version} @{CHAMPION_ALIAS} at {args.target}")

    if args.check:
        sample = X_valid.sample(min(2000, len(X_valid)), random_state=0)
        copy, target_mv = _load(args.target, version)
        if target_mv.tags.get("threshold") != source_mv.tags["threshold"]:
            print("Threshold tag was not copied", file=sys.stderr)
            return 1
        diff = np.abs(pipeline.predict_proba(sample)[:, 1] - copy.predict_proba(sample)[:, 1]).max()
        print(f"Check on {len(sample)} valid rows: max score difference {diff:.2e}")
        if diff > 1e-12:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
