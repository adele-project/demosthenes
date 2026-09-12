from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Shared by structural.py and combined.py, which differ only in which feature
# matrix they build (build_structural_matrix vs. build_combined_matrix) --
# the model-fitting logic itself is identical, so it lives here once.


def fit_logreg(
    X: pd.DataFrame,
    y: pd.Series,
    C: float = 1.0,
    class_weight: str | None = "balanced",
    random_state: int = 42,
    max_iter: int = 1000,
) -> Pipeline:
    """StandardScaler + LogisticRegression: text-length and gap features are on
    a much larger scale (up to ~175) than the one-hot columns, which otherwise
    stalls lbfgs convergence and makes raw coefficients hard to compare across
    features."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    C=C, class_weight=class_weight, random_state=random_state, max_iter=max_iter
                ),
            ),
        ]
    )
    model.fit(X, y)
    return model


def fit_hgb(
    X: pd.DataFrame,
    y: pd.Series,
    class_weight: str | None = "balanced",
    random_state: int = 42,
    **hgb_kwargs,
) -> HistGradientBoostingClassifier:
    """Chosen over RandomForestClassifier: natively handles missing values
    (NaN for conc's T/S) without an imputation step that would destroy the
    missingness signal, and natively handles categorical columns via
    categorical_features="from_dtype" -- no manual one-hot needed."""
    model = HistGradientBoostingClassifier(
        class_weight=class_weight,
        categorical_features="from_dtype",
        random_state=random_state,
        **hgb_kwargs,
    )
    model.fit(X, y)
    return model


def predict_scores(model, X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    X = X[list(model.feature_names_in_)]
    out = df.copy()
    out["pred_score"] = model.predict_proba(X)[:, 1]
    out["pred_label"] = (out["pred_score"] >= 0.5).astype(int)
    return out
