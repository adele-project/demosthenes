"""Invariants for the post-hoc full-window and transitive re-scorings.

Neither evaluation calls a model; both derive from already-captured predictions,
so these assertions are what stands in for a regression test.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.eval.full_window import clean_predictions, expand_to_full_window, load_candidates
from src.eval.metrics import compute_metrics, load_predictions
from src.eval.transitive import transitive_closure

REGRESSION_RUN = (
    "results/llm/f2_source_candidate_selection_dev_wsmall_gemini35_scored_full.jsonl"
)
# Computed during planning; see the plan file's verification section.
EXPECTED = dict(
    precision=0.250, recall=0.430, f1_link=0.317, macro_f1=0.646,
    window_coverage=0.997, oracle_recall=0.429, n_total=11268,
)
# Each split's wchain coverage shortfall is exactly its self-loop count.
EXPECTED_SELF_LOOPS = {"train": 2, "dev": 1, "test": 4}


def main() -> None:
    edges = pd.read_csv("data/raw/edges_df.csv")
    doc_stats = pd.read_csv("data/raw/doc_stats.csv")

    # -- windows nest, and the only gold links wchain cannot express are self-loops --
    for split, n_self_loops in EXPECTED_SELF_LOOPS.items():
        doc_ids = [line.strip() for line in open(f"data/{split}_ids.txt") if line.strip()]
        gold = edges[edges["doc_id"].isin(doc_ids)][["doc_id", "src_id", "tgt_id"]].drop_duplicates()
        keys = {}
        for window in ("wsmall", "wlarge", "wchain"):
            cand = load_candidates(split, window)
            keys[window] = set(zip(cand["doc_id"], cand["src_id"], cand["tgt_id"]))
        assert keys["wsmall"] <= keys["wlarge"] <= keys["wchain"], (
            f"{split}: windows do not nest"
        )
        uncovered = [
            row for row in gold.itertuples(index=False)
            if (row.doc_id, row.src_id, row.tgt_id) not in keys["wchain"]
        ]
        assert len(uncovered) == n_self_loops, (
            f"{split}: expected {n_self_loops} uncovered gold links, got {len(uncovered)}"
        )
        assert all(row.src_id == row.tgt_id for row in uncovered), (
            f"{split}: an uncovered gold link is not a self-loop: {uncovered}"
        )
    print("ok: windows nest; wchain's only gold shortfall is self-loops (2/1/4)")

    # -- closure is a fixed point, self-loop free, and disjoint from the annotation --
    for link_types in (("SUP",), None):
        closure = transitive_closure(edges, None, link_types)
        assert not (closure["src_id"] == closure["tgt_id"]).any(), "closure has a self-loop"
        gold_keys = set(zip(edges["doc_id"], edges["src_id"], edges["tgt_id"]))
        closure_keys = set(zip(closure["doc_id"], closure["src_id"], closure["tgt_id"]))
        assert not (gold_keys & closure_keys), "closure overlaps the annotation"
        # Relabel the closure rows to a composable type before re-composing --
        # they carry a distinct "*_trans" tag so the metrics merge can tell them
        # apart, which would otherwise exclude them from the second pass.
        composable = closure.assign(link_type=link_types[0] if link_types else "SUP")
        combined = pd.concat([edges[closure.columns], composable], ignore_index=True)
        again = transitive_closure(combined, None, link_types)
        assert again.empty, f"closure is not idempotent: {len(again)} further pairs"
    print("ok: closure is idempotent, self-loop free, disjoint from the annotation")

    # -- expansion preserves predictions and reproduces the known-good numbers --
    raw = load_predictions(REGRESSION_RUN)
    preds = clean_predictions(raw)
    as_run = compute_metrics(preds, edges, doc_stats)
    frame = expand_to_full_window(preds, load_candidates("dev", "wchain"))
    full = compute_metrics(frame, edges, doc_stats)
    assert int(frame["was_scored"].sum()) == len(preds), "expansion lost a scored pair"
    assert full.n_pos_predicted == as_run.n_pos_predicted, "expansion changed the predictions"
    assert abs(full.precision - as_run.precision) < 1e-9, "expansion moved precision"
    for field, expected in EXPECTED.items():
        actual = getattr(full, field)
        assert abs(actual - expected) < 5e-4, f"{field}: expected {expected}, got {actual}"
    print(f"ok: full-window re-scoring reproduces the known-good numbers for {Path(REGRESSION_RUN).name}")

    print("all post-hoc evaluation invariants hold")


if __name__ == "__main__":
    main()
