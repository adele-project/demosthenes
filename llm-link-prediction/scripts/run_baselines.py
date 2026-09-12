"""Train and evaluate the non-LLM baseline tiers (trivial, heuristic,
structural, text, combined) on dev or test, for one or both windows.

Dev runs sweep the requested model/window/threshold grid. Test runs are
protected by default: the script first selects the best configuration on dev
and then reports only that single configuration on test. Use
--allow-test-sweep only for diagnostics, not for final reporting.

Predictions for a run are written to a single results/baseline/{split}.jsonl
(one record per pair per tier/variant/window), plus a markdown summary table
and an interpretability note (tree rules, logreg coefficients).

    python scripts/run_baselines.py --split-eval dev
    python scripts/run_baselines.py --split-eval test --tier structural --window wlarge
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.baselines import combined, heuristic, reporting, structural, text_similarity, trivial
from src.data.loader import get_train_test_ids, load_components, load_edges
from src.eval.metrics import compute_metrics
from src.eval.run_card import eval_set_block, finalize_card, no_demos_block, start_card
from src.features.build_features import add_derived_columns, add_tfidf_cosine, fit_tfidf_vectorizer

_ALL_WINDOWS = ["wsmall", "wlarge"]
_ALL_TIERS = ["trivial", "heuristic", "structural", "text", "combined"]

# random_at_prior's pred_label is a genuine Bernoulli draw made at construction
# time; re-deriving it from pred_score (constant = train_prior) at each swept
# threshold would silently replace that draw with an all-0-or-all-1 constant.
_NO_THRESHOLD_SWEEP = {"random_at_prior"}

RESULTS_DIR = Path("results/baseline")


def _load_split(split: str, window: str, data_suffix: str = "") -> pd.DataFrame:
    df = pd.read_parquet(f"data/candidates_{split}_{window}{data_suffix}.parquet")
    return add_derived_columns(df)


def _apply_threshold(preds: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = preds.copy()
    out["pred_label"] = (out["pred_score"] >= threshold).astype(int)
    return out


def _to_records(
    preds: pd.DataFrame,
    variant: str,
    window: str,
    threshold: float,
    timestamp: str,
) -> list[dict]:
    return [
        {
            "doc_id": row.doc_id,
            "src_id": row.src_id,
            "tgt_id": row.tgt_id,
            "pred_label": int(row.pred_label),
            "pred_score": float(row.pred_score),
            "formulation": "baseline",
            "variant": variant,
            "window": window,
            "model": variant,
            "threshold": threshold,
            "timestamp": timestamp,
        }
        for row in preds.itertuples()
    ]


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def _thresholds_for_variant(variant_name: str, thresholds: list[float]) -> list[float]:
    if variant_name in _NO_THRESHOLD_SWEEP:
        return [0.5]
    return thresholds


def _logreg_note(title: str, model, top_n: int = 10) -> str:
    """model is a Pipeline(StandardScaler, LogisticRegression); coefficients
    are on the standardized scale, so magnitudes are comparable across
    features with very different raw units (e.g. text length vs. one-hot)."""
    logreg = model.named_steps["logreg"]
    coefs = sorted(zip(model.feature_names_in_, logreg.coef_[0]), key=lambda kv: -abs(kv[1]))
    lines = [f"### {title} coefficients (standardized, sorted by |weight|)", ""]
    lines += [f"- {name}: {coef:+.3f}" for name, coef in coefs[:top_n]]
    return "\n".join(lines)


def get_tier_variants(
    tier: str,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    components: pd.DataFrame,
    train_ids: list[str],
    seed: int,
) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    """Fit tier on train_df, score eval_df. Returns (variants, interpretability_notes)."""
    variants: list[tuple[str, pd.DataFrame]] = []
    notes: list[str] = []

    if tier == "trivial":
        train_prior = float(train_df["label"].mean())
        variants.append(("always_positive", trivial.predict_always_positive(eval_df)))
        variants.append(("majority_class", trivial.predict_majority_class(eval_df, train_prior)))
        variants.append(
            ("random_at_prior", trivial.predict_random_at_prior(eval_df, train_prior, seed=seed))
        )

    elif tier == "heuristic":
        variants.append(("rule", heuristic.rule_based_predict(eval_df)))
        tree = heuristic.fit_shallow_tree(train_df, random_state=seed)
        variants.append(("tree", heuristic.predict_with_tree(tree, eval_df)))
        notes.append(f"### Heuristic decision tree\n```\n{heuristic.print_tree_rules(tree)}```")

    elif tier == "structural":
        logreg = structural.fit_logreg(train_df, random_state=seed)
        variants.append(("logreg", structural.predict_scores(logreg, eval_df, encoding="linear")))
        notes.append(_logreg_note("Structural logreg", logreg))
        hgb = structural.fit_hgb(train_df, random_state=seed)
        variants.append(("hgb", structural.predict_scores(hgb, eval_df, encoding="tree")))

    elif tier == "text":
        cos_model = text_similarity.fit_cosine_baseline(train_df, random_state=seed)
        variants.append(
            ("tfidf_cosine", text_similarity.predict_cosine_baseline(cos_model, eval_df))
        )
        full_model, full_vec = text_similarity.fit_full_tfidf_linear(
            train_df, components, train_ids, random_state=seed
        )
        variants.append(
            ("tfidf_full", text_similarity.predict_full_tfidf_linear(full_model, full_vec, eval_df))
        )

    elif tier == "combined":
        logreg = combined.fit_logreg(train_df, random_state=seed)
        variants.append(("logreg", combined.predict_scores(logreg, eval_df, encoding="linear")))
        notes.append(_logreg_note("Combined logreg", logreg))
        hgb = combined.fit_hgb(train_df, random_state=seed)
        variants.append(("hgb", combined.predict_scores(hgb, eval_df, encoding="tree")))

    else:
        raise ValueError(f"Unknown tier: {tier!r}")

    return variants, notes


def select_best_on_dev(
    tiers: list[str],
    windows: list[str],
    thresholds: list[float],
    components: pd.DataFrame,
    edges: pd.DataFrame,
    doc_stats: pd.DataFrame,
    train_ids: list[str],
    seed: int,
    data_suffix: str,
) -> dict:
    """Pick the single baseline configuration on dev before touching test.

    This prevents accidental test-set model/window/threshold selection. The
    selected configuration is the one with highest dev Link-F1 (f1_link --
    the pooled link-class F1, not the per-document macro average); ties
    prefer higher precision, then higher recall for deterministic reporting.
    """
    best: dict | None = None

    for window in windows:
        train_df = _load_split("train", window, data_suffix)
        dev_df = _load_split("dev", window, data_suffix)

        vectorizer = fit_tfidf_vectorizer(components, train_ids)
        train_df = add_tfidf_cosine(train_df, vectorizer)
        dev_df = add_tfidf_cosine(dev_df, vectorizer)

        for tier in tiers:
            variants, _notes = get_tier_variants(
                tier, train_df, dev_df, components, train_ids, seed
            )
            for variant_name, preds in variants:
                for threshold in _thresholds_for_variant(variant_name, thresholds):
                    if variant_name in _NO_THRESHOLD_SWEEP:
                        thresholded = preds
                    else:
                        thresholded = _apply_threshold(preds, threshold)

                    metric = compute_metrics(thresholded, edges, doc_stats)
                    candidate = {
                        "tier": tier,
                        "variant_name": variant_name,
                        "base_variant": f"{tier}_{variant_name}",
                        "window": window,
                        "threshold": threshold,
                        "metric": metric,
                    }
                    candidate_key = (metric.f1_link, metric.precision, metric.recall)
                    best_key = (
                        best["metric"].f1_link,
                        best["metric"].precision,
                        best["metric"].recall,
                    ) if best is not None else None
                    if best is None or candidate_key > best_key:
                        best = candidate

    if best is None:
        raise RuntimeError("No dev configuration was evaluated; cannot select a test baseline.")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=_ALL_TIERS + ["all"], default="all")
    parser.add_argument("--window", choices=_ALL_WINDOWS + ["both"], default="both")
    parser.add_argument("--split-eval", choices=["dev", "test"], required=True)
    parser.add_argument("--thresholds", default="0.3,0.5,0.7")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-suffix",
        default="",
        help="Optional suffix for data inputs, e.g. '_ablation' reads *_ablation CSV/parquet/split files.",
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Suffix for result files, e.g. '_ablation' writes dev_ablation.jsonl. Defaults to --data-suffix.",
    )
    parser.add_argument(
        "--allow-test-sweep",
        action="store_true",
        help=(
            "Diagnostic only: allow threshold/model/window sweeps on test. "
            "By default, test evaluates only the best dev-selected configuration."
        ),
    )
    args = parser.parse_args()
    if args.output_suffix is None:
        args.output_suffix = args.data_suffix

    tiers = _ALL_TIERS if args.tier == "all" else [args.tier]
    windows = _ALL_WINDOWS if args.window == "both" else [args.window]
    thresholds = [float(t) for t in args.thresholds.split(",")]

    components = load_components(f"data/raw/components_df{args.data_suffix}.csv")
    edges = load_edges(f"data/raw/edges_df{args.data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{args.data_suffix}.csv")
    train_ids, _test_ids = get_train_test_ids(
        f"data/train_ids{args.data_suffix}.txt",
        f"data/test_ids{args.data_suffix}.txt",
    )

    selected_test_config = None
    if args.split_eval == "test" and not args.allow_test_sweep:
        selected_test_config = select_best_on_dev(
            tiers,
            windows,
            thresholds,
            components,
            edges,
            doc_stats,
            train_ids,
            args.seed,
            args.data_suffix,
        )
        tiers = [selected_test_config["tier"]]
        windows = [selected_test_config["window"]]
        thresholds = [selected_test_config["threshold"]]
        print(
            "Selected on dev: "
            f"{selected_test_config['base_variant']}@{selected_test_config['threshold']} "
            f"({selected_test_config['window']}, "
            f"dev Link-F1={selected_test_config['metric'].f1_link:.3f})"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    interpretability_sections: list[str] = []
    all_records: list[dict] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    eval_set_by_window: dict[str, dict] = {}
    variants_run: list[str] = []
    predictions_path = RESULTS_DIR / f"{args.split_eval}{args.output_suffix}.jsonl"
    summary_path = RESULTS_DIR / f"summary_{args.split_eval}{args.output_suffix}.md"

    # Written before the sweep starts so a run that dies partway still leaves a
    # card, and so wall_seconds covers the actual work. What the run turned out
    # to cover is patched in by finalize_card below.
    card = start_card(
        predictions_path,
        formulation="baseline",
        args=args,
        card_stem=f"baseline_{args.split_eval}{args.output_suffix}",
        # _write_jsonl opens the predictions file with mode "w", so each run
        # replaces the previous one rather than adding to it.
        appends_to_predictions=False,
        eval_set=eval_set_block(split=args.split_eval, window=args.window),
        model={"tiers": tiers, "seed": args.seed, "threshold_grid": thresholds},
        demonstrations=no_demos_block(
            "classical baseline -- there is no prompt and no in-context examples; "
            "models are fitted on the training split"
        ),
    )

    try:
        for window in windows:
            train_df = _load_split("train", window, args.data_suffix)
            eval_df = _load_split(args.split_eval, window, args.data_suffix)
            eval_set_by_window[window] = {
                "n_documents": int(eval_df["doc_id"].nunique()),
                "n_candidate_pairs": int(len(eval_df)),
                "n_positive_pairs": int((eval_df["label"] == 1).sum()),
                "n_train_pairs_fitted_on": int(len(train_df)),
            }

            vectorizer = fit_tfidf_vectorizer(components, train_ids)
            train_df = add_tfidf_cosine(train_df, vectorizer)
            eval_df = add_tfidf_cosine(eval_df, vectorizer)

            for tier in tiers:
                variants, notes = get_tier_variants(
                    tier, train_df, eval_df, components, train_ids, args.seed
                )
                if notes:
                    interpretability_sections.append(f"## {tier} ({window})\n\n" + "\n\n".join(notes))

                for variant_name, preds in variants:
                    base_variant = f"{tier}_{variant_name}"
                    if (
                        selected_test_config is not None
                        and base_variant != selected_test_config["base_variant"]
                    ):
                        continue
                    # After the skip: on a test run only the dev-selected variant is
                    # actually scored, and the card must list what ran, not what the
                    # tier could have produced.
                    variants_run.append(f"{base_variant} ({window})")

                    sweep = _thresholds_for_variant(variant_name, thresholds)

                    for threshold in sweep:
                        if variant_name in _NO_THRESHOLD_SWEEP:
                            # preserve the original stochastic draw rather than
                            # re-deriving pred_label from a constant pred_score
                            thresholded = preds
                        else:
                            thresholded = _apply_threshold(preds, threshold)
                        metric = compute_metrics(thresholded, edges, doc_stats)
                        summary_rows.append(
                            {
                                "formulation": "baseline",
                                "variant": f"{base_variant}@{threshold}",
                                "window": window,
                                "metric": metric,
                            }
                        )
                        if threshold == 0.5 or selected_test_config is not None:
                            all_records.extend(
                                _to_records(thresholded, base_variant, window, threshold, timestamp)
                            )

        _write_jsonl(all_records, predictions_path)

        table = reporting.format_expanded_table(summary_rows)
        summary_path.write_text(table + "\n", encoding="utf-8")
        print(table)

        if interpretability_sections:
            interp_path = RESULTS_DIR / f"interpretability{args.output_suffix}.md"
            interp_path.write_text("\n\n".join(interpretability_sections) + "\n", encoding="utf-8")
            print(f"\nInterpretability notes written to {interp_path}")
    finally:
        finalize_card(
            card,
            update={
                "eval_set": eval_set_block(
                    split=args.split_eval,
                    window=args.window,
                    extra={
                        "windows_run": windows,
                        "per_window": eval_set_by_window,
                        "fitted_on": "train split",
                    },
                ),
                "model": {
                    "models": sorted(set(variants_run)),
                    "tiers": tiers,
                    "seed": args.seed,
                    "threshold_grid": thresholds,
                    "note": (
                        "No LLM is involved. Every variant listed above is scored over "
                        "the full candidate set; the summary table reports each variant "
                        "at each threshold in the grid, while the prediction file keeps "
                        "only the threshold-0.5 rows (or the dev-selected config on a "
                        "test run)."
                    ),
                },
                "companion_files": {
                    "summary": str(summary_path),
                    "interpretability": (
                        str(RESULTS_DIR / f"interpretability{args.output_suffix}.md")
                        if interpretability_sections
                        else None
                    ),
                },
                "dev_selected_config": (
                    {
                        "base_variant": selected_test_config["base_variant"],
                        "window": selected_test_config["window"],
                        "threshold": selected_test_config["threshold"],
                        "dev_link_f1": round(selected_test_config["metric"].f1_link, 4),
                    }
                    if selected_test_config is not None
                    else None
                ),
            },
            n_rows_written=len(all_records),
            n_summary_rows=len(summary_rows),
        )

    print(f"\nPredictions written to {predictions_path}")
    print(f"Summary written to {summary_path}")
    print(f"Run card written to {card.path}")


if __name__ == "__main__":
    main()
