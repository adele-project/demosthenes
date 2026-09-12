from __future__ import annotations

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features.build_features import build_structural_matrix

# Reference thresholds from a hand grid-search over abs_gap in {3,4,5,7} on
# train (pooled F1), restricted to the two tag_pairs with any real link rate.
DEFAULT_GAP_THRESHOLDS = {"prem-conc": 3, "prem-prem": 3}


def rule_based_predict(
    df: pd.DataFrame,
    gap_thresholds: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Zero-training reference rule.

    pred_label=1 iff tag_pair is in gap_thresholds AND abs_gap <= its
    threshold. pred_score in {0.0, 1.0} -- the 0.3/0.5/0.7 threshold sweep
    is a documented no-op for this variant.

    df must already have derived columns from add_derived_columns().
    """
    thresholds = gap_thresholds if gap_thresholds is not None else DEFAULT_GAP_THRESHOLDS
    out = df.copy()

    threshold = out["tag_pair"].map(thresholds)
    matches = (out["abs_gap"] <= threshold).fillna(False)

    out["pred_score"] = matches.astype(float)
    out["pred_label"] = matches.astype(int)
    return out


def _tree_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Restricted feature set for Tier 1: abs_gap, is_forward, tag_pair
    one-hot only -- no T/S/text. This restriction (not the fact of fitting
    itself) is what keeps this tier distinct from Tier 2."""
    full = build_structural_matrix(df, encoding="linear")
    cols = ["abs_gap", "is_forward"] + [
        c for c in full.columns if c.startswith("tag_pair_")
    ]
    return full[cols]


def fit_shallow_tree(
    train_df: pd.DataFrame,
    max_depth: int = 3,
    class_weight: str | None = "balanced",
    random_state: int = 42,
) -> DecisionTreeClassifier:
    """Fit over EXACTLY abs_gap, is_forward, tag_pair-onehot.
    train_df must already have derived columns from add_derived_columns()."""
    X = _tree_feature_matrix(train_df)
    y = train_df["label"].astype(int)
    tree = DecisionTreeClassifier(
        max_depth=max_depth, class_weight=class_weight, random_state=random_state
    )
    tree.fit(X, y)
    return tree


def predict_with_tree(tree: DecisionTreeClassifier, df: pd.DataFrame) -> pd.DataFrame:
    X = _tree_feature_matrix(df)[list(tree.feature_names_in_)]
    out = df.copy()
    out["pred_score"] = tree.predict_proba(X)[:, 1]
    out["pred_label"] = (out["pred_score"] >= 0.5).astype(int)
    return out


def print_tree_rules(tree: DecisionTreeClassifier) -> str:
    return export_text(tree, feature_names=list(tree.feature_names_in_))
