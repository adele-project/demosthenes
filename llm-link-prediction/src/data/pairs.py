from __future__ import annotations

import pandas as pd

from src.features.build_features import chain_prefix

_PAIR_COLUMNS = [
    "doc_id",
    "src_id",
    "tgt_id",
    "label",
    "src_pos",
    "tgt_pos",
    "positional_gap",
    "src_text",
    "tgt_text",
    "src_tag_type",
    "tgt_tag_type",
    "src_T",
    "tgt_T",
    "src_S",
    "tgt_S",
]


def build_candidate_pairs(
    components: pd.DataFrame,
    edges: pd.DataFrame,
    doc_ids: list[str],
    window_neg: int = 6,
    window_pos: int = 14,
) -> pd.DataFrame:
    """
    For each doc in doc_ids, enumerate all ordered (src, tgt) pairs where
    -window_neg <= positional_gap <= window_pos  (gap = tgt_pos - src_pos, signed)
    AND src and tgt belong to the same argument chain (chain_prefix(src_id) ==
    chain_prefix(tgt_id)). Cross-chain pairs are never annotated links (EDA
    confirmed no edges cross chains), so they're excluded rather than kept as
    negatives. Label 1 if pair appears in edges, else 0.

    W_small: window_neg=3, window_pos=7   → gap ∈ [-3,  7]
    W_large: window_neg=6, window_pos=14  → gap ∈ [-6, 14]
    """
    frames: list[pd.DataFrame] = []

    for doc_id in doc_ids:
        doc_comps = components[components.doc_id == doc_id].sort_values("doc_position")
        comp_list = doc_comps.comp_id.tolist()
        chain_list = [chain_prefix(comp_id) for comp_id in comp_list]
        n = len(comp_list)
        if n < 2:
            continue

        comp_lookup = doc_comps.set_index("comp_id")
        pos_pairs = set(
            zip(
                edges.loc[edges.doc_id == doc_id, "src_id"],
                edges.loc[edges.doc_id == doc_id, "tgt_id"],
            )
        )

        rows = []
        for i in range(n):
            lo = max(0, i - window_neg)
            hi = min(n - 1, i + window_pos)
            for j in range(lo, hi + 1):
                if j == i:
                    continue
                if chain_list[j] != chain_list[i]:
                    continue
                src_id = comp_list[i]
                tgt_id = comp_list[j]
                src_row = comp_lookup.loc[src_id]
                tgt_row = comp_lookup.loc[tgt_id]
                rows.append(
                    {
                        "doc_id": doc_id,
                        "src_id": src_id,
                        "tgt_id": tgt_id,
                        "label": 1 if (src_id, tgt_id) in pos_pairs else 0,
                        "src_pos": i,
                        "tgt_pos": j,
                        "positional_gap": j - i,
                        "src_text": src_row["text"],
                        "tgt_text": tgt_row["text"],
                        "src_tag_type": src_row["tag_type"],
                        "tgt_tag_type": tgt_row["tag_type"],
                        "src_T": src_row["T"],
                        "tgt_T": tgt_row["T"],
                        "src_S": src_row["S"],
                        "tgt_S": tgt_row["S"],
                    }
                )

        if rows:
            frames.append(pd.DataFrame(rows, columns=_PAIR_COLUMNS))

    if not frames:
        return pd.DataFrame(columns=_PAIR_COLUMNS)

    return pd.concat(frames, ignore_index=True)
