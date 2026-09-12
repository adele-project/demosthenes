"""One-off: encode every component's text into a shared, cached embedding array.

The default builds the sentence-transformers MiniLM cache every k-NN run has
used so far. Pass a Gemini embedding model to build a parallel cache under its
own paths, e.g.

    python scripts/build_embeddings.py --model-name gemini-embedding-001

which writes data/embeddings_all_gemini_embedding_001_768.{npy,meta.json} and
data/embeddings_index_gemini_embedding_001_768.csv. Nothing overwrites the
MiniLM cache, so the two can be compared without a rebuild in between.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data.loader import load_components
from src.embeddings.encoder import (
    DEFAULT_MODEL,
    default_cache_paths,
    encode_components,
    load_cache_meta,
    partial_path_for,
    resolve_backend,
)
from src.embeddings.gemini import DEFAULT_IPM_LIMIT, DEFAULT_TASK_TYPE, DEFAULT_TPM_LIMIT
from src.llm.client import AllKeysExhaustedError


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-suffix", default="")
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        help="Embedding model. A 'gemini-embedding-*' or 'text-embedding-00*' name goes "
        "through the Gemini API; anything else is loaded with sentence-transformers.",
    )
    parser.add_argument(
        "--output-dim",
        type=int,
        default=None,
        help="Gemini only: Matryoshka output width (3072 native, 1536 or 768 truncations). "
        "Defaults to 768. Vectors below 3072 are renormalised locally, since the API "
        "only returns unit-norm vectors at full width.",
    )
    parser.add_argument(
        "--task-type",
        default=DEFAULT_TASK_TYPE,
        help="Gemini only: embedding task type. SEMANTIC_SIMILARITY is correct for demo "
        "retrieval, where query and pool entries are both component texts.",
    )
    parser.add_argument(
        "--cache-npy",
        default=None,
        help="Defaults to a path derived from --model-name/--output-dim, so each "
        "embedding configuration gets its own cache.",
    )
    parser.add_argument("--cache-index", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--rpm-limit",
        type=int,
        default=100,
        help="Gemini only: embedding requests started per minute.",
    )
    parser.add_argument(
        "--tpm-limit",
        type=int,
        default=DEFAULT_TPM_LIMIT,
        help="Gemini only: estimated input tokens per minute (free tier 30,000). "
        "Rarely the binding limit for this corpus.",
    )
    parser.add_argument(
        "--ipm-limit",
        type=int,
        default=DEFAULT_IPM_LIMIT,
        help="Gemini only: components embedded per minute. THIS is the binding "
        "constraint: every item in a batch is charged as its own request against "
        "the 100 RPM free-tier quota, so batching gives no quota relief. Raise it "
        "only if your key is on a paid tier.",
    )
    args = parser.parse_args()

    cache_npy, cache_index = default_cache_paths(args.model_name, args.output_dim, args.raw_suffix)
    cache_npy = args.cache_npy or cache_npy
    cache_index = args.cache_index or cache_index

    components = load_components(f"data/raw/components_df{args.raw_suffix}.csv")
    try:
        embeddings, index = encode_components(
            components,
            model_name=args.model_name,
            cache_npy=cache_npy,
            cache_index=cache_index,
            batch_size=args.batch_size,
            output_dimensionality=args.output_dim,
            task_type=args.task_type,
            rpm_limit=args.rpm_limit,
            tpm_limit=args.tpm_limit,
            ipm_limit=args.ipm_limit,
        )
    except AllKeysExhaustedError as exc:
        # Expected, not exceptional: the free tier's 1,000 items/day is smaller
        # than the corpus, so a full build takes several days of reruns.
        partial = partial_path_for(cache_npy)
        done = 0
        if partial.exists():
            with np.load(partial, allow_pickle=False) as payload:
                done = len(payload["embeddings"])
        print(f"\nQuota exhausted: {exc}")
        print(f"Progress checkpointed: {done}/{len(components)} components -> {partial}")
        print("Rerun the same command once quota resets; it resumes from the checkpoint.")
        raise SystemExit(2)
    meta = load_cache_meta(cache_npy)
    print(f"backend: {resolve_backend(args.model_name)} ({args.model_name})")
    print(f"embeddings shape: {embeddings.shape} -> {cache_npy}")
    print(f"index rows: {len(index)} -> {cache_index}")
    print(f"cache provenance: {meta.get('provenance')} (built by {meta.get('model_name')})")


if __name__ == "__main__":
    main()
