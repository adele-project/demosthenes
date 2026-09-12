from __future__ import annotations

import numpy as np
import pandas as pd


def predict_always_positive(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pred_score"] = 1.0
    out["pred_label"] = 1
    return out


def predict_majority_class(df: pd.DataFrame, train_prior: float) -> pd.DataFrame:
    """Predicts the class with the higher prior on train. train_prior < 0.5 in
    every split here, so this always predicts "no link" (equivalent to an
    always-negative baseline, which is why that variant isn't kept separately)."""
    majority_label = 1 if train_prior > 0.5 else 0
    out = df.copy()
    out["pred_score"] = float(majority_label)
    out["pred_label"] = majority_label
    return out


def predict_random_at_prior(df: pd.DataFrame, train_prior: float, seed: int = 42) -> pd.DataFrame:
    """Bernoulli draws at the train positive rate. pred_score is the constant
    train_prior (the model's actual "belief"), not the drawn 0/1."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["pred_score"] = train_prior
    out["pred_label"] = rng.binomial(1, train_prior, size=len(out))
    return out
