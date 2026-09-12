from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

TAG_PAIR_CATEGORIES = ["prem-prem", "prem-conc", "conc-prem", "conc-conc"]
T_CATEGORIES = ["Legal", "Factual", "Mixed", "NA"]
SAME_T_CATEGORIES = ["same", "different", "na"]

_PREFIX_RE = re.compile(r"^([A-Z])")

STRUCTURAL_NUMERIC_COLUMNS = [
    "positional_gap",
    "abs_gap",
    "is_forward",
    "s_jaccard",
    "s_overlap_count",
    "s_both_present",
    "src_len_words",
    "tgt_len_words",
    "len_ratio",
]
STRUCTURAL_CATEGORICAL_COLUMNS = ["tag_pair", "src_T_norm", "tgt_T_norm", "same_T_cat"]


def normalize_T(raw: str | None) -> str:
    """"L"->"Legal", "F"->"Factual", "L|F"/"F|L"->"Mixed", NaN->"NA"."""
    if pd.isna(raw):
        return "NA"
    parts = set(str(raw).split("|"))
    if parts == {"L"}:
        return "Legal"
    if parts == {"F"}:
        return "Factual"
    return "Mixed"


def _parse_s_set(raw: str | None) -> set[str]:
    if pd.isna(raw):
        return set()
    return set(str(raw).split("|"))


def chain_prefix(comp_id: str) -> str | None:
    """Leading chain letter of a component id, e.g. "A9"->"A", "F8bis"->"F".

    Matches the regex used in notebooks/eda_link_prediction.ipynb's
    get_prefix() so this agrees with edges_df.same_chain. Used by
    src.data.pairs.build_candidate_pairs to restrict candidates to
    same-chain pairs.
    """
    match = _PREFIX_RE.match(str(comp_id))
    return match.group(1) if match else None


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pure function: adds every derived feature column used by the baseline tiers.

    Does not encode/one-hot anything — that's build_structural_matrix's job,
    so the derivation logic isn't duplicated between the tree and linear encodings.
    """
    out = df.copy()

    out["abs_gap"] = out["positional_gap"].abs()
    out["is_forward"] = out["positional_gap"] > 0
    out["tag_pair"] = out["src_tag_type"] + "-" + out["tgt_tag_type"]

    out["src_T_norm"] = out["src_T"].map(normalize_T)
    out["tgt_T_norm"] = out["tgt_T"].map(normalize_T)
    out["same_T_cat"] = np.where(
        (out["src_T_norm"] == "NA") | (out["tgt_T_norm"] == "NA"),
        "na",
        np.where(out["src_T_norm"] == out["tgt_T_norm"], "same", "different"),
    )

    src_s_sets = out["src_S"].map(_parse_s_set)
    tgt_s_sets = out["tgt_S"].map(_parse_s_set)
    out["s_both_present"] = (src_s_sets.map(bool) & tgt_s_sets.map(bool)).astype(float)
    out["s_overlap_count"] = [len(a & b) for a, b in zip(src_s_sets, tgt_s_sets)]
    out["s_jaccard"] = [
        (len(a & b) / len(a | b)) if (a | b) else 0.0
        for a, b in zip(src_s_sets, tgt_s_sets)
    ]

    out["src_len_words"] = out["src_text"].fillna("").str.split().str.len()
    out["tgt_len_words"] = out["tgt_text"].fillna("").str.split().str.len()
    out["len_ratio"] = out["src_len_words"] / (out["tgt_len_words"] + 1)

    return out


def build_structural_matrix(df: pd.DataFrame, encoding: str = "tree") -> pd.DataFrame:
    """Turn a (derived-column) candidate-pair frame into a model-ready feature matrix.

    encoding="tree":   numeric columns + pandas.Categorical columns (fixed
                        categories including "NA"), NaNs preserved -> feed
                        straight into HistGradientBoostingClassifier
                        (categorical_features="from_dtype").
    encoding="linear":  fully numeric, fixed-column one-hot via the *_CATEGORIES
                        constants (not pd.get_dummies on the fly, so dev/test
                        never produce a different column set than train)
                        -> LogisticRegression.
    """
    if encoding not in ("tree", "linear"):
        raise ValueError(f"Unknown encoding: {encoding!r}")

    numeric = df[STRUCTURAL_NUMERIC_COLUMNS].astype(float)

    if encoding == "tree":
        categorical = pd.DataFrame(index=df.index)
        categorical["tag_pair"] = pd.Categorical(df["tag_pair"], categories=TAG_PAIR_CATEGORIES)
        categorical["src_T_norm"] = pd.Categorical(df["src_T_norm"], categories=T_CATEGORIES)
        categorical["tgt_T_norm"] = pd.Categorical(df["tgt_T_norm"], categories=T_CATEGORIES)
        categorical["same_T_cat"] = pd.Categorical(df["same_T_cat"], categories=SAME_T_CATEGORIES)
        return pd.concat([numeric, categorical], axis=1)

    one_hot = pd.DataFrame(index=df.index)
    for value in TAG_PAIR_CATEGORIES:
        one_hot[f"tag_pair_{value}"] = (df["tag_pair"] == value).astype(float)
    for col, categories in [
        ("src_T_norm", T_CATEGORIES),
        ("tgt_T_norm", T_CATEGORIES),
        ("same_T_cat", SAME_T_CATEGORIES),
    ]:
        for value in categories:
            one_hot[f"{col}_{value}"] = (df[col] == value).astype(float)
    return pd.concat([numeric, one_hot], axis=1)


def fit_tfidf_vectorizer(
    components: pd.DataFrame,
    train_ids: list[str],
    **tfidf_kwargs,
) -> TfidfVectorizer:
    """Fit on de-duplicated component text (one row per comp_id) restricted to
    train_ids -- NOT the pair-level candidate frame, which repeats a component's
    text once per window neighbor and would bias IDF weights toward components
    with many neighbors. Reused via .transform() across both windows and dev/test.
    """
    train_components = components[components.doc_id.isin(train_ids)]
    texts = train_components["text"].fillna("").tolist()
    vectorizer = TfidfVectorizer(**tfidf_kwargs)
    vectorizer.fit(texts)
    return vectorizer


def add_tfidf_cosine(df: pd.DataFrame, vectorizer: TfidfVectorizer) -> pd.DataFrame:
    """Adds tfidf_cosine_sim = row-wise cosine(vectorizer(src_text), vectorizer(tgt_text))."""
    out = df.copy()
    src_vecs = vectorizer.transform(out["src_text"].fillna(""))
    tgt_vecs = vectorizer.transform(out["tgt_text"].fillna(""))

    src_norm = np.sqrt(src_vecs.multiply(src_vecs).sum(axis=1)).A.ravel()
    tgt_norm = np.sqrt(tgt_vecs.multiply(tgt_vecs).sum(axis=1)).A.ravel()
    dot = np.asarray(src_vecs.multiply(tgt_vecs).sum(axis=1)).ravel()

    denom = src_norm * tgt_norm
    cosine = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    out["tfidf_cosine_sim"] = cosine
    return out


def build_combined_matrix(df: pd.DataFrame, encoding: str = "tree") -> pd.DataFrame:
    """build_structural_matrix(df, encoding) with tfidf_cosine_sim appended.

    df must already have derived columns (add_derived_columns) and
    tfidf_cosine_sim (add_tfidf_cosine) computed.
    """
    matrix = build_structural_matrix(df, encoding=encoding)
    matrix["tfidf_cosine_sim"] = df["tfidf_cosine_sim"].values
    return matrix
