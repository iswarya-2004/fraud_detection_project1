"""Step 3.8: SHAP explanations for the tree-model pipeline.

SHAP splits one prediction into per-feature contributions that add up to the model's
output (in log-odds for boosted trees):

    model output = base value + sum(SHAP value of each feature)

Global view: mean |SHAP| per feature = how much the feature moves predictions overall.
Local view:  one transaction's SHAP values = why *that* transaction got its score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Run X through every step except the model, skipping resamplers.

    Resamplers (SMOTE, undersampling) only act during fit; at prediction time they are
    skipped, so explanations see exactly what the model sees in production.
    """
    out = X
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):
            continue
        out = step.transform(out)
    return out


def tree_shap(pipeline, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values (fraud class, log-odds) for each row of X."""
    features = model_input(pipeline, X)
    explanation = shap.TreeExplainer(pipeline.steps[-1][1])(features)
    if explanation.values.ndim == 3:  # some models return one slice per class
        explanation = explanation[:, :, 1]
    return explanation


def global_importance(explanation: shap.Explanation) -> pd.Series:
    """Mean |SHAP| per feature, as a share of the total (sums to 1)."""
    mean_abs = np.abs(explanation.values).mean(axis=0)
    s = pd.Series(mean_abs, index=explanation.feature_names)
    return (s / s.sum()).sort_values(ascending=False)


def top_reasons(explanation: shap.Explanation, row: int, k: int = 5) -> pd.DataFrame:
    """The k features that pushed one transaction's score the most (either direction)."""
    values = explanation.values[row]
    data = explanation.data[row]
    df = pd.DataFrame({"feature": explanation.feature_names, "value": data, "shap": values}).assign(
        abs_shap=lambda d: d["shap"].abs()
    )
    return df.nlargest(k, "abs_shap").drop(columns="abs_shap").reset_index(drop=True)
