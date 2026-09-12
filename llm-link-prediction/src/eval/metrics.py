from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


@dataclass
class MetricResult:
    precision: float
    recall: float
    f1: float  # per-document macro average of link-class F1 -- NOT comparable to Santin et al.'s "macro"; see macro_f1
    f1_link: float  # link-class F1 pooled over all rows -- Santin et al. 2023 Table 6 "link" column
    f1_no_link: float  # no-link-class F1 pooled over all rows -- Table 6 "no-link" column
    macro_f1: float  # (f1_link + f1_no_link) / 2, pooled -- Table 6 "Avg." column; use this to compare to the paper
    n_pos_predicted: int
    n_pos_actual: int
    n_total: int
    window_coverage: float
    oracle_recall: float
    n_true_edges: int
    f1_by_link_type: dict[str, float] = field(default_factory=dict)
    f1_by_size_bucket: dict[str, float] = field(default_factory=dict)


def compute_metrics(
    preds: pd.DataFrame,
    edges: pd.DataFrame,
    doc_stats: pd.DataFrame,
) -> MetricResult:
    required = {"doc_id", "src_id", "tgt_id", "pred_label", "label"}
    missing = required - set(preds.columns)
    if missing:
        raise ValueError(f"preds is missing required columns: {sorted(missing)}")

    frame = preds.copy()
    frame["label"] = frame["label"].astype(int)
    frame["pred_label"] = frame["pred_label"].astype(int)

    precision = precision_score(frame["label"], frame["pred_label"], zero_division=0)
    recall = recall_score(frame["label"], frame["pred_label"], zero_division=0)
    macro_doc_f1 = _macro_f1_by_doc(frame)
    f1_link = f1_score(frame["label"], frame["pred_label"], pos_label=1, zero_division=0)
    f1_no_link = f1_score(frame["label"], frame["pred_label"], pos_label=0, zero_division=0)

    edge_types = edges[["doc_id", "src_id", "tgt_id", "link_type"]].drop_duplicates()
    with_types = frame.merge(edge_types, on=["doc_id", "src_id", "tgt_id"], how="left")
    f1_by_link_type = _f1_by_link_type(with_types)

    size_lookup = doc_stats[["doc_id", "size_bucket"]].drop_duplicates()
    with_sizes = frame.merge(size_lookup, on="doc_id", how="left")
    f1_by_size_bucket = _f1_by_group(with_sizes, "size_bucket")

    n_true_edges, window_coverage, oracle_recall = _coverage_and_oracle_recall(frame, edges)

    return MetricResult(
        precision=float(precision),
        recall=float(recall),
        f1=float(macro_doc_f1),
        f1_link=float(f1_link),
        f1_no_link=float(f1_no_link),
        macro_f1=float((f1_link + f1_no_link) / 2.0),
        n_pos_predicted=int(frame["pred_label"].sum()),
        n_pos_actual=int(frame["label"].sum()),
        n_total=int(len(frame)),
        window_coverage=window_coverage,
        oracle_recall=oracle_recall,
        n_true_edges=n_true_edges,
        f1_by_link_type=f1_by_link_type,
        f1_by_size_bucket=f1_by_size_bucket,
    )


def _coverage_and_oracle_recall(frame: pd.DataFrame, edges: pd.DataFrame) -> tuple[int, float, float]:
    """How much of the eval documents' true edge set `frame` could possibly
    recover, and how much it actually recovered.

    `frame` is usually a windowed (and now same-chain-filtered) candidate
    set, not every true edge in the document -- edges outside the window
    never appear as rows at all, so `recall` above is recall *within
    frame*, not recall over all annotated links. window_coverage is the
    ceiling that omission imposes (n true edges present as candidates /
    n true edges total); oracle_recall = recall * window_coverage is the
    actual end-to-end recall against every annotated edge in these docs.
    Also correctly reflects any additional loss from row sampling (e.g. the
    LLM pairwise eval's --limit/--sample-balanced), since it only looks at
    which true edges are actually present in `frame`.
    """
    eval_doc_ids = frame["doc_id"].unique()
    true_edges = edges.loc[
        edges["doc_id"].isin(eval_doc_ids), ["doc_id", "src_id", "tgt_id"]
    ].drop_duplicates()
    n_true_edges = int(len(true_edges))
    if n_true_edges == 0:
        return 0, 0.0, 0.0

    window_coverage = float(frame["label"].sum()) / n_true_edges
    true_positives = int(((frame["label"] == 1) & (frame["pred_label"] == 1)).sum())
    oracle_recall = true_positives / n_true_edges
    return n_true_edges, window_coverage, oracle_recall


def load_predictions(jsonl_path: str) -> pd.DataFrame:
    records: list[dict] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {jsonl_path}") from exc
    return pd.DataFrame.from_records(records)


def format_results_table(results: dict[str, MetricResult]) -> str:
    lines = [
        "| Formulation | Precision | Recall | Coverage | Oracle Recall | Macro-F1 | N Pred | N Actual | N Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            "| "
            f"{name} | "
            f"{result.precision:.3f} | "
            f"{result.recall:.3f} | "
            f"{result.window_coverage:.3f} | "
            f"{result.oracle_recall:.3f} | "
            f"{result.f1:.3f} | "
            f"{result.n_pos_predicted} | "
            f"{result.n_pos_actual} | "
            f"{result.n_total} |"
        )
    return "\n".join(lines)


def _macro_f1_by_doc(frame: pd.DataFrame) -> float:
    scores = [
        f1_score(group["label"], group["pred_label"], zero_division=0)
        for _, group in frame.groupby("doc_id")
    ]
    return float(sum(scores) / len(scores)) if scores else 0.0


def _f1_by_link_type(frame: pd.DataFrame) -> dict[str, float]:
    scores: dict[str, float] = {}
    for link_type in sorted(frame["link_type"].dropna().unique()):
        subset = frame[(frame["label"] == 0) | (frame["link_type"] == link_type)]
        scores[str(link_type)] = float(
            f1_score(subset["label"], subset["pred_label"], zero_division=0)
        )
    return scores


def _f1_by_group(frame: pd.DataFrame, group_col: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for group_name, group in frame.dropna(subset=[group_col]).groupby(group_col):
        scores[str(group_name)] = float(
            f1_score(group["label"], group["pred_label"], zero_division=0)
        )
    return scores
