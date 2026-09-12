"""Attribute a run's false positives to transitive links, and re-score against
a gold set relaxed to include the transitive closure.

If A supports B and B supports C, then A -> C follows from the annotation even
though it is not annotated. This asks how much of a run's error is that, rather
than arbitrary. Scoring happens on the full-window (wchain) frame, because most
closure pairs are long-range and fall outside wsmall/wlarge entirely.

Note the prompts instruct the model *not* to emit transitive links (see
src/llm/prompts.py), so the relaxed metrics reward behaviour the prompt
suppressed. The false-positive attribution is the primary result; the relaxed
metrics are secondary and must be labelled as such.

Calls no model; provenance comes from the parent run's card.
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
from src.eval.transitive import closure_types_arg, transitive_closure

_KEYS = ["doc_id", "src_id", "tgt_id"]

_METRIC_HEADER = [
    "| Gold set | Precision | Recall | Coverage | Oracle Recall | "
    "Link-F1 | No-Link-F1 | Macro-F1 | N Pred | N Actual | N Total |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def _metric_row(name: str, metric) -> str:
    return (
        f"| {name} | {metric.precision:.3f} | {metric.recall:.3f} | "
        f"{metric.window_coverage:.3f} | {metric.oracle_recall:.3f} | "
        f"{metric.f1_link:.3f} | {metric.f1_no_link:.3f} | {metric.macro_f1:.3f} | "
        f"{metric.n_pos_predicted} | {metric.n_pos_actual} | {metric.n_total} |"
    )


def _share(count: int, total: int) -> str:
    return f"{count} | {count / total:.1%}" if total else f"{count} | –"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to a prediction JSONL.")
    parser.add_argument(
        "--closure-types",
        default="SUP",
        help='Link types to compose. "SUP" (default) applies SUP o SUP -> SUP; '
        '"all" composes any two edges regardless of type.',
    )
    parser.add_argument("--window", default=FULL_WINDOW, help="Window to score against.")
    parser.add_argument("--split", default=None, help="Override the split inferred from the JSONL.")
    parser.add_argument("--data-suffix", default="")
    parser.add_argument("--output", default=None, help="Also write the markdown report here.")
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

    frame = expand_to_full_window(preds, candidates)
    doc_ids = sorted(frame["doc_id"].unique())

    link_types = closure_types_arg(args.closure_types)
    closure = transitive_closure(edges, doc_ids, link_types)
    assert not (closure["src_id"] == closure["tgt_id"]).any(), "closure contains a self-loop"

    gold = edges[edges["doc_id"].isin(doc_ids)]
    gold_keys = set(zip(gold["doc_id"], gold["src_id"], gold["tgt_id"]))
    closure_keys = set(zip(closure["doc_id"], closure["src_id"], closure["tgt_id"]))
    assert not (gold_keys & closure_keys), "closure overlaps the annotated edges"
    reverse_keys = {(d, t, s) for d, s, t in gold_keys | closure_keys}

    # -- primary: what the false positives actually are -----------------------
    fp = frame[(frame["label"] == 0) & (frame["pred_label"] == 1)]
    fp_keys = list(zip(fp["doc_id"], fp["src_id"], fp["tgt_id"]))
    n_fp = len(fp_keys)
    n_trans = sum(key in closure_keys for key in fp_keys)
    n_rev = sum(key not in closure_keys and key in reverse_keys for key in fp_keys)
    n_other = n_fp - n_trans - n_rev

    # -- secondary: metrics against the relaxed gold set ----------------------
    strict = compute_metrics(frame, edges, doc_stats)
    relaxed_frame = frame.copy()
    is_closure = relaxed_frame.set_index(_KEYS).index.isin(closure_keys)
    relaxed_frame.loc[is_closure, "label"] = 1
    relaxed_edges = pd.concat([edges, closure], ignore_index=True)
    relaxed = compute_metrics(relaxed_frame, relaxed_edges, doc_stats)
    # Relaxing can only turn false positives into true positives, so precision cannot
    # fall. Recall *can* fall: the closure pairs also enter recall's denominator, and
    # the model was told not to predict them.
    assert relaxed.precision >= strict.precision - 1e-9, (
        "relaxing the gold set cannot lower precision "
        f"({strict.precision:.6f} -> {relaxed.precision:.6f})"
    )
    assert relaxed.n_pos_predicted == strict.n_pos_predicted, (
        "relaxing the gold set must not change what the model predicted"
    )

    n_closure_in_window = int(is_closure.sum())
    rule = "any link type" if link_types is None else " o ".join(link_types) + " composition"

    lines = [
        f"# Transitive-link analysis: `{Path(args.predictions).name}`",
        "",
        f"Split `{split}`, {len(doc_ids)} document(s), scored on the full-window "
        f"(`{args.window}`) frame of {len(frame)} pairs. Closure rule: {rule}. "
        f"{len(closure)} transitive pairs implied, {n_closure_in_window} of them present as "
        f"candidates. Annotated gold links in these documents: {len(gold_keys)}. No model was called.",
        "",
        "## False positives by kind",
        "",
        "| Kind | Count | Share of FP |",
        "|---|---:|---:|",
        f"| Transitive consequence of gold links | {_share(n_trans, n_fp)} |",
        f"| Reverse of a gold or transitive link | {_share(n_rev, n_fp)} |",
        f"| Neither | {_share(n_other, n_fp)} |",
        f"| **All false positives** | **{n_fp}** | 100.0% |",
        "",
        "## Metrics against the relaxed gold set (secondary)",
        "",
        "The prompts instruct the model to emit only direct links, so these figures reward "
        "behaviour the prompt suppressed. Read them as a diagnostic, not as performance.",
        "",
        *_METRIC_HEADER,
        _metric_row("Annotated only", strict),
        _metric_row(f"Annotated + closure ({rule})", relaxed),
    ]
    report = "\n".join(lines)
    print(report)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
