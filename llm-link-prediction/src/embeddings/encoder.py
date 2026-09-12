from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.embeddings.gemini import (
    DEFAULT_IPM_LIMIT,
    DEFAULT_TASK_TYPE,
    DEFAULT_TPM_LIMIT,
    GeminiEmbedder,
    is_gemini_model,
)

# The encoder every k-NN selector used before Gemini embeddings existed. Kept as
# the default so an unflagged run reproduces every result captured up to now.
DEFAULT_MODEL = "all-MiniLM-L6-v2"

# gemini-embedding-001 is Matryoshka-trained at 3072 and truncatable to 1536 or
# 768. 768 is the default here: it is the cheapest of the three to store (2542
# components fit in 7.8 MB rather than 31 MB) and the closest in width to the
# 384-dim MiniLM baseline it is being compared against, so the comparison is
# about the encoder rather than about vector width.
DEFAULT_GEMINI_DIM = 768


def resolve_backend(model_name: str) -> str:
    return "gemini" if is_gemini_model(model_name) else "sentence-transformers"


def resolve_output_dim(model_name: str, output_dimensionality: int | None) -> int | None:
    """Fill in the Gemini default width.

    Called by *every* consumer of the width (path derivation, filename tags,
    encoding) so that omitting `--embedding-dim` and passing `--embedding-dim
    768` are the same configuration. When only the encoder resolved the default,
    the two spellings produced different cache paths, and the implicit one
    silently rebuilt rather than reusing the explicit one's cache.
    """
    if resolve_backend(model_name) == "gemini" and output_dimensionality is None:
        return DEFAULT_GEMINI_DIM
    return output_dimensionality


def embedding_tag(model_name: str, output_dimensionality: int | None = None) -> str:
    """Filename fragment identifying an embedding configuration.

    Empty for the default MiniLM setup, so the paths every existing run and
    every committed cache file already use stay byte-identical -- a rename there
    would orphan `data/embeddings_all.npy` and silently trigger a rebuild.
    """
    output_dimensionality = resolve_output_dim(model_name, output_dimensionality)
    if model_name == DEFAULT_MODEL and output_dimensionality is None:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    if output_dimensionality is not None:
        slug = f"{slug}_{output_dimensionality}"
    return f"_{slug}"


def default_cache_paths(
    model_name: str = DEFAULT_MODEL,
    output_dimensionality: int | None = None,
    data_suffix: str = "",
) -> tuple[str, str]:
    """(npy, index) cache paths for an embedding configuration.

    The configuration is part of the path, not just of the file's contents, so
    two encoders cannot end up writing to one cache. `data_suffix` keeps its
    existing meaning (which raw dataset), and is orthogonal to the embedding tag.
    """
    tag = embedding_tag(model_name, output_dimensionality)
    return (
        f"data/embeddings_all{tag}{data_suffix}.npy",
        f"data/embeddings_index{tag}{data_suffix}.csv",
    )


def meta_path_for(cache_npy) -> Path:
    return Path(cache_npy).with_suffix(".meta.json")


def index_path_for(cache_npy) -> Path:
    """The index CSV paired with an embeddings array. Rewrites only the leading
    `embeddings_all` of the *filename*, so a directory containing that string
    (or a repeat of it later in the name) cannot corrupt the result."""
    path = Path(cache_npy)
    name = path.name
    if not name.startswith("embeddings_all"):
        raise ValueError(f"{cache_npy} is not a recognised embeddings cache filename")
    return path.with_name("embeddings_index" + name[len("embeddings_all") :]).with_suffix(".csv")


def partial_path_for(cache_npy) -> Path:
    """Where an unfinished Gemini build parks its progress. Separate from the
    real cache path so a half-built array can never be mistaken for a finished
    one by encode_components' cache-hit branch or by a selector."""
    return Path(cache_npy).with_suffix(".partial.npz")


def _load_partial(cache_npy, texts_sha: str) -> np.ndarray | None:
    """Rows completed by an earlier session of the same build, or None.

    Keyed on the SHA of the exact texts being encoded: if the corpus changed
    since the checkpoint was written, the saved rows describe different
    components and resuming would silently interleave two datasets."""
    path = partial_path_for(cache_npy)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as payload:
        if str(payload["texts_sha256"]) != texts_sha:
            print(f"Ignoring stale checkpoint {path} (component texts have changed)")
            return None
        return payload["embeddings"]


def load_cache_meta(cache_npy) -> dict:
    """What produced the cache at `cache_npy`, for the run card.

    Caches written before the sidecar existed have no meta file. Those are
    MiniLM by construction (it was the only backend), so they are reported as
    such with an explicit `provenance` marker rather than being silently
    presented as a recorded fact.
    """
    path = meta_path_for(cache_npy)
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["provenance"] = "recorded"
        return meta
    return {
        "model_name": DEFAULT_MODEL,
        "backend": "sentence-transformers",
        "provenance": "assumed -- cache predates the embedding-provenance sidecar",
    }


def _texts_sha256(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _check_cache_matches(cache_npy, meta: dict, model_name: str, output_dimensionality) -> None:
    """Refuse to hand back a cache built by a different encoder.

    This is the single most damaging silent failure available here: pointing a
    Gemini run at the MiniLM cache would produce a full set of predictions
    labelled `embedding_model=gemini-embedding-001` that were in fact retrieved
    with MiniLM vectors, and nothing downstream could detect it.
    """
    cached_model = meta.get("model_name")
    if cached_model == model_name and meta.get("output_dimensionality") == output_dimensionality:
        return
    if meta.get("provenance", "").startswith("assumed") and model_name == DEFAULT_MODEL:
        return
    npy_path, _ = default_cache_paths(model_name, output_dimensionality)
    raise ValueError(
        f"{cache_npy} was built with model={cached_model!r} "
        f"(output_dimensionality={meta.get('output_dimensionality')!r}), but "
        f"model={model_name!r} (output_dimensionality={output_dimensionality!r}) was "
        f"requested. Point --embedding-cache-npy at {npy_path} instead, or delete the "
        "existing cache to rebuild it."
    )


def encode_components(
    components: pd.DataFrame,
    model_name: str = DEFAULT_MODEL,
    cache_npy: str | None = None,
    cache_index: str | None = None,
    batch_size: int = 64,
    output_dimensionality: int | None = None,
    task_type: str = DEFAULT_TASK_TYPE,
    api_keys: list[str] | None = None,
    rpm_limit: int = 100,
    tpm_limit: int = DEFAULT_TPM_LIMIT,
    ipm_limit: int = DEFAULT_IPM_LIMIT,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Encode every component's text into a shared, cached embedding array.

    Loads (embeddings, index) from cache_npy/cache_index if both already exist,
    so downstream selectors never need to load an embedding model at prompt-build
    time -- only this one-time build does. The cache is validated against
    `model_name` before it is returned (see _check_cache_matches).

    `model_name` selects the backend: a Gemini embedding model goes through the
    API (`src/embeddings/gemini.py`), anything else through sentence-transformers.
    `output_dimensionality` and `task_type` apply to the Gemini backend only.
    """
    backend = resolve_backend(model_name)
    output_dimensionality = resolve_output_dim(model_name, output_dimensionality)
    if backend != "gemini" and output_dimensionality is not None:
        raise ValueError(
            f"output_dimensionality is a Gemini-only setting; {model_name!r} uses "
            "sentence-transformers, whose width is fixed by the model."
        )

    if cache_npy is None or cache_index is None:
        default_npy, default_index = default_cache_paths(model_name, output_dimensionality)
        cache_npy = cache_npy or default_npy
        cache_index = cache_index or default_index

    cache_npy_path = Path(cache_npy)
    cache_index_path = Path(cache_index)
    if cache_npy_path.exists() and cache_index_path.exists():
        meta = load_cache_meta(cache_npy_path)
        _check_cache_matches(cache_npy_path, meta, model_name, output_dimensionality)
        embeddings = np.load(cache_npy_path)
        index = pd.read_csv(cache_index_path)
        return embeddings, index

    ordered = components.reset_index(drop=True)
    texts = ordered["text"].fillna("").tolist()

    if backend == "gemini":
        embedder = GeminiEmbedder(
            model=model_name,
            api_keys=api_keys,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            ipm_limit=ipm_limit,
            task_type=task_type,
            output_dimensionality=output_dimensionality,
        )
        texts_sha = _texts_sha256(texts)
        done = _load_partial(cache_npy_path, texts_sha)
        done_offset = 0 if done is None else len(done)
        if done_offset:
            print(f"Resuming from checkpoint: {done_offset}/{len(texts)} already embedded")
        print(
            f"Encoding {len(texts) - done_offset} components with {model_name} "
            f"(dim={output_dimensionality})"
        )

        def checkpoint(new_rows: np.ndarray) -> None:
            combined = new_rows if done is None else np.concatenate([done, new_rows])
            np.savez(
                partial_path_for(cache_npy_path),
                embeddings=combined,
                texts_sha256=texts_sha,
            )

        remaining = texts[done_offset:]
        if not remaining:
            # A checkpoint holding every row means the previous session died
            # between its last batch and np.save. Finish from it rather than
            # calling encode() with an empty list, whose (0,)-shaped result
            # cannot be concatenated onto the (n, dim) checkpoint.
            print("Checkpoint is already complete; writing the cache from it.")
            embeddings = done
        else:
            new_rows = embedder.encode(
                remaining,
                batch_size=batch_size,
                on_batch=checkpoint,
                done_offset=done_offset,
            )
            embeddings = new_rows if done is None else np.concatenate([done, new_rows])
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
        ).astype(np.float32)

    index = ordered[["doc_id", "comp_id"]].reset_index().rename(columns={"index": "row_idx"})

    cache_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_npy_path, embeddings)
    index.to_csv(cache_index_path, index=False)
    meta_path_for(cache_npy_path).write_text(
        json.dumps(
            {
                "model_name": model_name,
                "backend": backend,
                "dim": int(embeddings.shape[1]),
                "n_components": int(embeddings.shape[0]),
                "output_dimensionality": output_dimensionality,
                "task_type": task_type if backend == "gemini" else None,
                "texts_sha256": _texts_sha256(texts),
                "created": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    partial_path_for(cache_npy_path).unlink(missing_ok=True)
    return embeddings, index
