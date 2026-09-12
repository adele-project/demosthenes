from __future__ import annotations

import pandas as pd

from src.baselines import sklearn_common
from src.features.build_features import build_combined_matrix


def fit_logreg(train_df: pd.DataFrame, **kwargs):
    """Tier 2's structural features + Tier 3's tfidf_cosine_sim, one classifier.
    train_df must already have derived columns (add_derived_columns) and
    tfidf_cosine_sim (add_tfidf_cosine)."""
    X = build_combined_matrix(train_df, encoding="linear")
    return sklearn_common.fit_logreg(X, train_df["label"].astype(int), **kwargs)


def fit_hgb(train_df: pd.DataFrame, **kwargs):
    """train_df must already have derived columns (add_derived_columns) and
    tfidf_cosine_sim (add_tfidf_cosine)."""
    X = build_combined_matrix(train_df, encoding="tree")
    return sklearn_common.fit_hgb(X, train_df["label"].astype(int), **kwargs)


def predict_scores(model, df: pd.DataFrame, encoding: str) -> pd.DataFrame:
    """encoding must match whichever encoding the model was fit with
    ("linear" for fit_logreg, "tree" for fit_hgb)."""
    X = build_combined_matrix(df, encoding=encoding)
    return sklearn_common.predict_scores(model, X, df)
