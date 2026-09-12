"""Verify every embedding cache in data/, and that they are mutually comparable.

Run after building a new cache with scripts/build_embeddings.py. The point of
the cross-cache checks is the encoder comparison itself: a MiniLM run and a
Gemini run are only a controlled comparison if both selectors resolve
(doc_id, comp_id) to the same component, so the indices must agree row for row.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data.loader import load_components
from src.embeddings.encoder import (
    DEFAULT_MODEL,
    _texts_sha256,
    index_path_for,
    load_cache_meta,
    meta_path_for,
)

components = load_components("data/raw/components_df.csv")
expected_n = len(components)
expected_sha = _texts_sha256(components["text"].fillna("").tolist())

caches = sorted(Path("data").glob("embeddings_all*.npy"))
assert caches, "No embedding caches found under data/ — run scripts/build_embeddings.py"
# NOTE: this glob also picks up caches built for an alternate --raw-suffix
# dataset, which would fail the row-count check below against the default
# components file. No such dataset exists today; if one is added, give this
# script a --raw-suffix argument rather than loosening the assertions.

reference_index: pd.DataFrame | None = None
reference_name = ""
checked = 0

for npy_path in caches:
    index_path = index_path_for(npy_path)
    assert index_path.exists(), f"{npy_path} has no matching index at {index_path}"

    embeddings = np.load(npy_path)
    index = pd.read_csv(index_path)
    meta = load_cache_meta(npy_path)

    assert embeddings.ndim == 2, f"{npy_path}: expected a 2-D array, got shape {embeddings.shape}"
    assert len(embeddings) == expected_n, (
        f"{npy_path}: {len(embeddings)} rows but components_df.csv has {expected_n} — "
        "the cache predates a data rebuild and must be regenerated"
    )
    assert len(index) == expected_n, f"{index_path}: {len(index)} rows, expected {expected_n}"
    assert set(index.columns) >= {"doc_id", "comp_id", "row_idx"}, f"{index_path}: missing columns"
    assert sorted(index.row_idx) == list(range(expected_n)), (
        f"{index_path}: row_idx is not a 0..n-1 permutation, so selectors would index "
        "the wrong component"
    )
    assert not index.duplicated(["doc_id", "comp_id"]).any(), (
        f"{index_path}: duplicate (doc_id, comp_id) — selector lookups would be ambiguous"
    )

    assert np.isfinite(embeddings).all(), f"{npy_path}: contains NaN or inf"
    norms = np.linalg.norm(embeddings, axis=1)
    assert (norms > 0).all(), (
        f"{npy_path}: {(norms == 0).sum()} all-zero rows — cosine similarity is undefined for these"
    )

    # A cache with no sidecar predates the provenance record and is MiniLM by
    # construction; anything else must say what built it.
    if meta.get("provenance") == "recorded":
        assert meta["dim"] == embeddings.shape[1], (
            f"{meta_path_for(npy_path)}: records dim={meta['dim']} but the array is "
            f"{embeddings.shape[1]}-wide"
        )
        assert meta["n_components"] == expected_n, f"{meta_path_for(npy_path)}: stale n_components"
        assert meta.get("texts_sha256") == expected_sha, (
            f"{meta_path_for(npy_path)}: was built from different component texts than "
            "data/raw/components_df.csv currently holds — regenerate it"
        )
    else:
        assert meta["model_name"] == DEFAULT_MODEL and embeddings.shape[1] == 384, (
            f"{npy_path} has no provenance sidecar, so it can only be the legacy "
            f"384-dim {DEFAULT_MODEL} cache, but it is {embeddings.shape[1]}-wide"
        )

    if reference_index is None:
        reference_index, reference_name = index, npy_path.name
    else:
        pd.testing.assert_frame_equal(
            index[["doc_id", "comp_id", "row_idx"]].reset_index(drop=True),
            reference_index[["doc_id", "comp_id", "row_idx"]].reset_index(drop=True),
            obj=f"{index_path} vs {reference_name}",
        )

    checked += 1
    print(
        f"OK {npy_path.name}: {embeddings.shape[0]}x{embeddings.shape[1]} "
        f"model={meta.get('model_name')} provenance={meta.get('provenance')}"
    )

print(f"Embeddings OK — {checked} cache(s) verified and mutually index-aligned")
