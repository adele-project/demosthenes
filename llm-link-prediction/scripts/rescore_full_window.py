"""Re-score a windowed run against the full (wchain) candidate set.

Pairs the run never saw, because they fell outside its window, are forced to
pred_label=0 and so count as true or false negatives instead of being absent
rows. Makes runs captured at different windows directly comparable. Calls no
model; provenance comes from the parent run's card.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.eval.full_window import (
    FULL_WINDOW,
    clean_predictions,
    expand_to_full_window,
    infer_split,
    load_candidates,
)
from src.eval.metrics import compute_metrics, load_predictions

_HEADER = [
    "| Scoring | Precision | Recall | Coverage | Oracle Recall | "
    "Link-F1 | No-Link-F1 | Macro-F1 | Macro-F1 (per-doc) | "
    "N Pred | N Actual | N Total |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def _row(name: str, metric) -> str:
    return (
        f"| {name} | {metric.precision:.3f} | {metric.recall:.3f} | "
        f"{metric.window_coverage:.3f} | {metric.oracle_recall:.3f} | "
        f"{metric.f1_link:.3f} | {metric.f1_no_link:.3f} | {metric.macro_f1:.3f} | "
        f"{metric.f1:.3f} | {metric.n_pos_predicted} | {metric.n_pos_actual} | "
        f"{metric.n_total} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to a prediction JSONL captured at any window.")
    parser.add_argument("--window", default=FULL_WINDOW, help="Target window to score against.")
    parser.add_argument("--split", default=None, help="Override the split inferred from the JSONL.")
    parser.add_argument("--data-suffix", default="")
    parser.add_argument(
        "--all-docs",
        action="store_true",
        help="Score over every document in the split, not only those the run covered. "
        "Charges a partial run for documents it never attempted.",
    )
    parser.add_argument("--output", default=None, help="Also write the markdown table here.")
    args = parser.parse_args()

    raw = load_predictions(args.predictions)
    if raw.empty:
        raise ValueError("No predictions found.")
    preds = clean_predictions(raw)
    if preds.empty:
        raise ValueError("No successful predictions found.")

    split = args.split or infer_split(preds)
    candidates = load_candidates(split, args.window, args.data_suffix)
    edges = pd.read_csv(f"data/raw/edges_df{args.data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{args.data_suffix}.csv")

    as_run = compute_metrics(preds, edges, doc_stats)
    expanded = expand_to_full_window(
        preds, candidates, restrict_to_scored_docs=not args.all_docs
    )
    full = compute_metrics(expanded, edges, doc_stats)

    n_docs = expanded["doc_id"].nunique()
    expected = len(
        candidates
        if args.all_docs
        else candidates[candidates["doc_id"].isin(preds["doc_id"].unique())]
    )
    assert len(expanded) == expected, f"expanded {len(expanded)} rows, expected {expected}"
    assert abs(full.precision - as_run.precision) < 1e-9, (
        "expansion added no positive predictions, so precision must not move "
        f"({as_run.precision:.6f} -> {full.precision:.6f})"
    )
    assert full.recall <= as_run.recall + 1e-9, "expansion can only add false negatives"

    unseen = len(expanded) - len(preds)
    unseen_pos = int(expanded.loc[~expanded["was_scored"], "label"].sum())

    table = "\n".join(
        _HEADER
        + [_row(f"As run ({preds['window'].iloc[0] if 'window' in preds.columns else '?'})", as_run)]
        + [_row(f"Full window ({args.window})", full)]
    )
    header = (
        f"# Full-window re-scoring: `{Path(args.predictions).name}`\n\n"
        f"Split `{split}`, {n_docs} document(s), scored against "
        f"`data/candidates_{split}_{args.window}{args.data_suffix}.parquet`.\n\n"
        f"{unseen} pairs the run never saw are forced to `pred_label = 0`; "
        f"{unseen_pos} of them are gold links and become false negatives, the "
        f"remaining {unseen - unseen_pos} become true negatives. "
        "No model was called.\n\n"
        "Precision is unchanged by construction, since the expansion adds no positive "
        "predictions. Recall and Link-F1 fall. Coverage rises to the full-window ceiling, "
        "so Recall converges on Oracle Recall. **Macro-F1 rises**, because the added true "
        "negatives inflate the no-link class -- the full-window Macro-F1 is not comparable "
        "with the as-run Macro-F1, nor with Santin et al.'s within-window figures.\n\n"
    )
    print(header + table)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(header + table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
