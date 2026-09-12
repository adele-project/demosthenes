"""Verification checks for the baseline tiers -- mirrors scripts/verify_phase0.py."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.baselines import structural, trivial
from src.data.loader import load_edges
from src.eval.metrics import compute_metrics, load_predictions
from src.features.build_features import add_derived_columns, chain_prefix

RESULTS_DIR = Path("results/baseline")

edges = load_edges()
doc_stats = pd.read_csv("data/raw/doc_stats.csv")

train_df = add_derived_columns(pd.read_parquet("data/candidates_train_wsmall.parquet"))
dev_df = add_derived_columns(pd.read_parquet("data/candidates_dev_wsmall.parquet"))

train_prior = float(train_df["label"].mean())
assert train_prior < 0.5, "expected a minority-positive class; majority_class invariant below assumes this"

# --- Trivial tier invariants ---
maj_preds = trivial.predict_majority_class(dev_df, train_prior)
assert maj_preds["pred_label"].sum() == 0, "majority_class should predict all-negative given train_prior < 0.5"
assert compute_metrics(maj_preds, edges, doc_stats).recall == 0.0

pos_preds = trivial.predict_always_positive(dev_df)
assert compute_metrics(pos_preds, edges, doc_stats).recall == 1.0

# --- Candidate generation invariant ---
same_chain = dev_df["src_id"].map(chain_prefix) == dev_df["tgt_id"].map(chain_prefix)
assert same_chain.all(), "build_candidate_pairs must never emit a cross-chain pair"

# --- Structural model sanity ---
logreg = structural.fit_logreg(train_df, random_state=42)
train_scores = structural.predict_scores(logreg, train_df, encoding="linear")
assert train_scores["pred_score"].notna().all()
assert train_scores["pred_score"].between(0, 1).all()

train_metric = compute_metrics(train_scores, edges, doc_stats)
floor_metric = compute_metrics(trivial.predict_majority_class(train_df, train_prior), edges, doc_stats)
assert train_metric.f1 >= floor_metric.f1, "structural logreg should clear the trivial floor on train"

# --- JSONL round-trip fidelity ---
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
tmp_path = RESULTS_DIR / "_verify_roundtrip.jsonl"
records = [
    {
        "doc_id": row.doc_id,
        "src_id": row.src_id,
        "tgt_id": row.tgt_id,
        "pred_label": int(row.pred_label),
        "pred_score": float(row.pred_score),
        "formulation": "baseline",
        "variant": "verify",
        "window": "wsmall",
        "model": "verify",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    for row in train_scores.itertuples()
]
with tmp_path.open("w", encoding="utf-8") as fh:
    for record in records:
        fh.write(json.dumps(record) + "\n")

reloaded = load_predictions(str(tmp_path))
merged = reloaded.merge(
    train_df[["doc_id", "src_id", "tgt_id", "label"]], on=["doc_id", "src_id", "tgt_id"]
)
reloaded_metric = compute_metrics(merged, edges, doc_stats)
assert abs(reloaded_metric.f1 - train_metric.f1) < 1e-9, "JSONL round-trip changed the computed metric"
tmp_path.unlink()

# --- End-to-end smoke test ---
result = subprocess.run(
    [sys.executable, "scripts/run_baselines.py", "--tier", "all", "--window", "both", "--split-eval", "dev"],
    capture_output=True,
    text=True,
)
assert result.returncode == 0, f"run_baselines.py failed:\n{result.stdout}\n{result.stderr}"

_EXPECTED_VARIANTS = {
    "trivial": ["always_positive", "majority_class", "random_at_prior"],
    "heuristic": ["rule", "tree"],
    "structural": ["logreg", "hgb"],
    "text": ["tfidf_cosine", "tfidf_full"],
    "combined": ["logreg", "hgb"],
}

predictions_path = RESULTS_DIR / "dev.jsonl"
assert predictions_path.exists(), f"missing expected results file: {predictions_path}"
all_preds = load_predictions(str(predictions_path))
assert len(all_preds) > 0, f"empty results file: {predictions_path}"

seen = set(zip(all_preds["variant"], all_preds["window"]))
for window in ["wsmall", "wlarge"]:
    for tier, variant_names in _EXPECTED_VARIANTS.items():
        for variant in variant_names:
            key = (f"{tier}_{variant}", window)
            assert key in seen, f"missing predictions for {key} in {predictions_path}"

assert (RESULTS_DIR / "summary_dev.md").exists()
assert (RESULTS_DIR / "interpretability.md").exists()

print("Baseline verification OK")
