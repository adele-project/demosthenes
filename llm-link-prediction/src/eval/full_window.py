"""Re-score a windowed run against the full candidate set for its documents.

A run captured at wsmall only scores the pairs it was shown; the pairs outside
that window are absent rows, so they land in neither the numerator nor the
denominator of precision/recall. Their omission surfaces only as the recall
ceiling reported as Coverage.

Expanding the frame to wchain and forcing every unseen pair to pred_label=0
makes those pairs count as true or false negatives instead, which is what
allows runs captured at different windows to be compared directly.
"""
from __future__ import annotations

import pandas as pd

from src.features.build_features import chain_prefix

FULL_WINDOW = "wchain"


def clean_predictions(raw: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate then drop errored rows -- the canonical recipe.

    Order matters: prediction files are append-mode, and --resume re-issues any
    unit whose earlier attempt errored, so a retried pair appears as an error
    row followed by a clean one. Deduplicating with keep="last" lets the retry
    win; filtering errors first would instead discard the pair entirely. This
    mirrors scripts/build_results_table.py:_score_llm_file.
    """
    preds = raw.drop_duplicates(["doc_id", "src_id", "tgt_id"], keep="last")
    if "error" in preds.columns:
        preds = preds[preds["error"].isna()]
    return preds


def expand_to_full_window(
    preds: pd.DataFrame,
    candidates: pd.DataFrame,
    restrict_to_scored_docs: bool = True,
) -> pd.DataFrame:
    """Left-join preds onto the full candidate set, unseen pairs as pred_label=0.

    `label` is taken from the candidate table, so it is authoritative even for
    pairs the run never saw. By default the frame is restricted to the documents
    the run actually covered, so a partial run is not charged for documents it
    never attempted.
    """
    keys = ["doc_id", "src_id", "tgt_id"]
    missing = set(keys) - set(candidates.columns)
    if missing or "label" not in candidates.columns:
        raise ValueError(f"candidates is missing required columns: {sorted(missing | {'label'} - set(candidates.columns))}")

    frame = candidates[keys + ["label"]].copy()
    if restrict_to_scored_docs:
        frame = frame[frame["doc_id"].isin(preds["doc_id"].unique())]

    pred_keys = set(map(tuple, preds[keys].itertuples(index=False, name=None)))
    frame_keys = set(map(tuple, frame[keys].itertuples(index=False, name=None)))
    stray = pred_keys - frame_keys
    if stray:
        cross_chain = sum(
            chain_prefix(src_id) != chain_prefix(tgt_id) for _, src_id, tgt_id in stray
        )
        detail = ""
        if cross_chain:
            detail = (
                f" {cross_chain} of them are cross-chain, which today's candidate "
                "construction excludes (src/data/pairs.py) -- the run was almost certainly "
                "captured against a candidate table built before the same-chain filter, so "
                "it cannot be re-scored against the current one."
            )
        raise ValueError(
            f"{len(stray)} scored pairs are absent from the target candidate set, "
            f"e.g. {sorted(stray)[:3]}.{detail}"
        )

    scored = preds[keys + ["pred_label"]].copy()
    if "pred_score" in preds.columns:
        scored["pred_score"] = preds["pred_score"]
    merged = frame.merge(scored, on=keys, how="left")
    merged["pred_label"] = merged["pred_label"].fillna(0).astype(int)
    if "pred_score" in merged.columns:
        merged["pred_score"] = merged["pred_score"].fillna(0.0)
    merged["label"] = merged["label"].astype(int)
    merged["was_scored"] = merged.set_index(keys).index.isin(pred_keys)
    return merged


def load_candidates(split: str, window: str = FULL_WINDOW, data_suffix: str = "") -> pd.DataFrame:
    return pd.read_parquet(f"data/candidates_{split}_{window}{data_suffix}.parquet")


def infer_split(preds: pd.DataFrame) -> str:
    if "split" not in preds.columns:
        raise ValueError("Predictions carry no split field; pass --split explicitly.")
    splits = sorted(preds["split"].dropna().unique())
    if len(splits) != 1:
        raise ValueError(f"Predictions span multiple splits {splits}; pass --split explicitly.")
    return str(splits[0])
