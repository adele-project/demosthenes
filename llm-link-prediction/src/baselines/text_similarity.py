from __future__ import annotations

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.features.build_features import fit_tfidf_vectorizer


def fit_cosine_baseline(
    train_df: pd.DataFrame,
    class_weight: str | None = "balanced",
    random_state: int = 42,
) -> LogisticRegression:
    """Primary Tier-3 model: single-feature LogisticRegression on
    tfidf_cosine_sim -- a learned monotonic threshold on the lexical-overlap
    signal. train_df must already have tfidf_cosine_sim from add_tfidf_cosine()."""
    X = train_df[["tfidf_cosine_sim"]]
    y = train_df["label"].astype(int)
    model = LogisticRegression(class_weight=class_weight, random_state=random_state)
    model.fit(X, y)
    return model


def predict_cosine_baseline(model: LogisticRegression, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pred_score"] = model.predict_proba(df[["tfidf_cosine_sim"]])[:, 1]
    out["pred_label"] = (out["pred_score"] >= 0.5).astype(int)
    return out


def _full_tfidf_matrix(df: pd.DataFrame, vectorizer: TfidfVectorizer):
    src = vectorizer.transform(df["src_text"].fillna(""))
    tgt = vectorizer.transform(df["tgt_text"].fillna(""))
    return hstack([src, tgt]).tocsr()


def fit_full_tfidf_linear(
    train_df: pd.DataFrame,
    components: pd.DataFrame,
    train_ids: list[str],
    max_features: int = 2000,
    min_df: int = 3,
    class_weight: str | None = "balanced",
    random_state: int = 42,
) -> tuple[LogisticRegression, TfidfVectorizer]:
    """OPTIONAL standalone ablation only -- NOT merged into Tier 4. Fits its
    own capped vectorizer (max_features/min_df, unlike the shared
    full-vocabulary vectorizer used for tfidf_cosine_sim) on train component
    text, then hstacks [tfidf(src_text), tfidf(tgt_text)] into one
    LogisticRegression. Reported standalone."""
    vectorizer = fit_tfidf_vectorizer(
        components, train_ids, max_features=max_features, min_df=min_df
    )
    X = _full_tfidf_matrix(train_df, vectorizer)
    y = train_df["label"].astype(int)
    model = LogisticRegression(
        class_weight=class_weight, random_state=random_state, max_iter=1000
    )
    model.fit(X, y)
    return model, vectorizer


def predict_full_tfidf_linear(
    model: LogisticRegression, vectorizer: TfidfVectorizer, df: pd.DataFrame
) -> pd.DataFrame:
    X = _full_tfidf_matrix(df, vectorizer)
    out = df.copy()
    out["pred_score"] = model.predict_proba(X)[:, 1]
    out["pred_label"] = (out["pred_score"] >= 0.5).astype(int)
    return out
