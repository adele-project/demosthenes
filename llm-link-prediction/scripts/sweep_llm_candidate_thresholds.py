"""Re-score candidate-selection JSONL outputs across confidence thresholds."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.eval.metrics import compute_metrics, load_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to candidate-selection JSONL predictions.")
    parser.add_argument("--data-suffix", default="")
    parser.add_argument(
        "--thresholds",
        default="0.2,0.3,0.4,0.5,0.6,0.7",
        help="Comma-separated confidence thresholds to evaluate.",
    )
    parser.add_argument(
        "--top1-per-source",
        action="store_true",
        help="After thresholding, keep only the highest-confidence positive target for each source.",
    )
    parser.add_argument(
        "--secondary-thresholds",
        default=None,
        help="Comma-separated stricter thresholds; each also marks additional (non-top1) candidates "
        "per source as linked if their score clears it, to test capturing rare multi-link sources. "
        "Requires --top1-per-source.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to also write the markdown table to (in addition to printing it).",
    )
    args = parser.parse_args()

    if args.secondary_thresholds and not args.top1_per_source:
        raise ValueError("--secondary-thresholds requires --top1-per-source.")

    preds = load_predictions(args.predictions)
    if preds.empty:
        raise ValueError("No predictions found.")
    preds = preds.drop_duplicates(["doc_id", "src_id", "tgt_id"], keep="last")
    preds = preds[preds.get("error").isna()] if "error" in preds.columns else preds
    if preds.empty:
        raise ValueError("No successful predictions found.")
    if "pred_score" not in preds.columns:
        raise ValueError("Predictions must include pred_score.")

    edges = pd.read_csv(f"data/raw/edges_df{args.data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{args.data_suffix}.csv")
    thresholds = [float(value.strip()) for value in args.thresholds.split(",") if value.strip()]
    secondary_thresholds = (
        [float(value.strip()) for value in args.secondary_thresholds.split(",") if value.strip()]
        if args.secondary_thresholds
        else [None]
    )

    lines = [
        "| Threshold | Secondary | Precision | Recall | Coverage | Oracle Recall | "
        "Link-F1 | No-Link-F1 | Macro-F1 | Macro-F1 (per-doc) | "
        "N Pred | N Actual | N Total | Multi-link Sources |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for threshold in thresholds:
        for secondary_threshold in secondary_thresholds:
            frame = preds.copy()
            frame["pred_label"] = (frame["pred_score"].astype(float) >= threshold).astype(int)
            if secondary_threshold is not None:
                frame["pred_label"] = _top1_plus_secondary(frame, secondary_threshold)
            elif args.top1_per_source:
                frame["pred_label"] = _top1_per_source(frame)
            metric = compute_metrics(frame, edges, doc_stats)
            multi_link_sources = _multi_link_group_count(frame)
            secondary_label = f"{secondary_threshold:.2f}" if secondary_threshold is not None else "-"
            lines.append(
                "| "
                f"{threshold:.2f} | "
                f"{secondary_label} | "
                f"{metric.precision:.3f} | "
                f"{metric.recall:.3f} | "
                f"{metric.window_coverage:.3f} | "
                f"{metric.oracle_recall:.3f} | "
                f"{metric.f1_link:.3f} | "
                f"{metric.f1_no_link:.3f} | "
                f"{metric.macro_f1:.3f} | "
                f"{metric.f1:.3f} | "
                f"{metric.n_pos_predicted} | "
                f"{metric.n_pos_actual} | "
                f"{metric.n_total} | "
                f"{multi_link_sources} |"
            )

    table = "\n".join(lines)
    print(table)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Secondary-threshold (multi-link) sweep — `{args.predictions}`\n\n"
            "Post-hoc re-scoring: keeps today's top1 pick per source (highest-confidence "
            "candidate at or above `Threshold`), and additionally marks any other candidate "
            "in that source group as linked if its score clears the stricter `Secondary` "
            "threshold — testing whether a rare second/third true link can be captured "
            "without reopening the door to low/medium-confidence false positives. "
            "`Secondary = -` is the plain top1 baseline (no secondary tier). "
            "`Multi-link Sources` = number of source groups with 2+ positive predictions "
            "after scoring.\n\n"
        )
        output_path.write_text(header + table + "\n", encoding="utf-8")
        print(f"\nWrote {output_path}")


def _top1_per_source(frame: pd.DataFrame) -> pd.Series:
    labels = pd.Series(0, index=frame.index, dtype=int)
    positives = frame[frame["pred_label"] == 1]
    if positives.empty:
        return labels
    best_indices = positives.groupby(["doc_id", "src_id"])["pred_score"].idxmax()
    labels.loc[best_indices] = 1
    return labels


def _top1_plus_secondary(frame: pd.DataFrame, secondary_threshold: float) -> pd.Series:
    labels = pd.Series(0, index=frame.index, dtype=int)
    positives = frame[frame["pred_label"] == 1]
    if positives.empty:
        return labels
    best_indices = positives.groupby(["doc_id", "src_id"])["pred_score"].idxmax()
    labels.loc[best_indices] = 1
    extra_indices = positives[positives["pred_score"] >= secondary_threshold].index
    labels.loc[extra_indices] = 1
    return labels


def _multi_link_group_count(frame: pd.DataFrame) -> int:
    positive_counts = frame[frame["pred_label"] == 1].groupby(["doc_id", "src_id"]).size()
    return int((positive_counts > 1).sum())


if __name__ == "__main__":
    main()
