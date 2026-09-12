"""Config-field presence tracking and fingerprinting for results/llm/*.jsonl files.

Several prediction-record fields (`selector`, `num_shots`, `top1_per_source`,
`temperature`, `max_chain_size`) were added to the schema partway through the
project (see PLAN.md's "Shared Contract" section). A file predating a field's
introduction has the column entirely absent, which looks identical to "column
present but value is None" once read via `.get()` -- those are different run
configs (a run that predates `--temperature` hardcoded temperature=0; a run with
`--temperature` omitted uses the provider default), so every consumer must check
key presence, not just the value. `diary/GUIDELINES.md` documents this trap for
humans writing diary entries by hand; this module encodes the same rule in code
so `scripts/build_results_table.py` and `scripts/audit_llm_runs.py` don't each
reimplement (and potentially disagree on) it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

# Formulation-specific fields added to the prediction-record schema partway
# through the project -- need presence-vs-null tracking, not just a value lookup.
CONFIG_FIELDS = (
    "selector",
    "num_shots",
    "threshold",
    "top1_per_source",
    "temperature",
    "max_chain_size",
    "balance_pool_size",
    "n_pos_shots",
    "n_neg_shots",
    "demo_order",
    "mmr_lambda",
    "mmr_pool_size",
    "hybrid_text_weight",
    "hybrid_pool_size",
    # Added 2026-08-15 with the Gemini embedding backend. Absent on every run
    # before then, all of which used sentence-transformers all-MiniLM-L6-v2 --
    # the only encoder that existed -- so unlike `selector` this field's legacy
    # value IS confidently known; see _embedding_config in build_results_table.py.
    "embedding_model",
    "embedding_dim",
    # Added 2026-09-01 with the legal experts' prompt revision. Absent means the
    # record predates it, i.e. the run used the v1 prompts and the v1 component
    # format (ids, scheme S, positional gap, judgment name all shown) -- like
    # `embedding_model`, the legacy value is known rather than merely unrecorded.
    "prompt_version",
    # Added 2026-09-03. How many of a retrieved demo's candidate targets were
    # shown; absent, or present-and-null, both mean the whole candidate list --
    # so like `embedding_model` the legacy value is known, not merely unrecorded.
    "demo_max_candidates",
)

# Fields shared by every formulation since Phase 0 (see PLAN.md's Shared
# Contract) -- always present, so no has_*_field tracking needed.
CORE_FIELDS = ("formulation", "variant", "model", "window", "prompt_style", "split")


def extract_llm_config(raw: pd.DataFrame) -> dict:
    """Pull every identity/config field from `raw` (as returned by
    `load_predictions`), recording both the value and whether the column exists
    at all for each schema-versioned field in CONFIG_FIELDS."""
    first = raw.iloc[0]
    config: dict = {field: first.get(field) for field in CORE_FIELDS}
    for field in CONFIG_FIELDS:
        has_field = field in raw.columns
        config[field] = first.get(field) if has_field else None
        config[f"has_{field}_field"] = has_field
    return config


def fingerprint_key(row: dict) -> tuple:
    """Canonical hashable key identifying a run's config, for grouping files that
    represent the same experiment (e.g. an aborted run and its rerun, or an
    accidental duplicate). Two files share a fingerprint only if they match on
    every field in CORE_FIELDS and on both the value *and presence* of every
    field in CONFIG_FIELDS."""
    parts = [row.get(field) for field in CORE_FIELDS]
    for field in CONFIG_FIELDS:
        parts.append(row.get(field))
        parts.append(row.get(f"has_{field}_field"))
    return tuple(parts)


def manifest_hash(paths: list[str], *, name_only: list[str] | None = None) -> str:
    """sha256 over the raw bytes of every path (sorted by path first, so the
    result doesn't depend on glob order). Hashes file *content*, not mtime --
    mtime doesn't survive git clone/checkout and would cause false staleness
    positives in scripts/verify_results_table.py.

    `name_only` paths contribute their names but not their bytes. Run cards go
    here: results_table.md's Card column depends on which cards exist, not on
    what they say, and their contents legitimately change on every rerun (each
    card records a timestamp, and scripts/verify_baselines.py re-runs
    run_baselines.py). Hashing their bytes would mark the table stale forever."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.encode("utf-8"))
        digest.update(Path(path).read_bytes())
    for path in sorted(name_only or []):
        digest.update(b"name-only:")
        digest.update(path.encode("utf-8"))
    return digest.hexdigest()
