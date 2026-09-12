"""Run zero-shot source-to-candidates LLM link selection."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from dotenv import load_dotenv

from src.data.loader import load_components
from src.embeddings.encoder import (
    DEFAULT_MODEL as DEFAULT_EMBEDDING_MODEL,
    default_cache_paths,
    embedding_tag,
    encode_components,
    load_cache_meta,
    resolve_backend,
)
from src.embeddings.gemini import DEFAULT_TASK_TYPE as DEFAULT_EMBEDDING_TASK_TYPE
from src.eval.metrics import compute_metrics, load_predictions
from src.eval.run_card import (
    dynamic_demos_block,
    eval_set_block,
    finalize_card,
    inline_demos_block,
    no_demos_block,
    start_card,
)
from src.llm.client import (
    DEFAULT_KEY_ENVS,
    AllKeysExhaustedError,
    create_client,
)
from src.llm.parsing import strip_thought
from src.llm.prompts import (
    CANDIDATE_SELECTION_SYSTEM,
    PROMPT_VERSION,
    build_candidate_selection_dynamic_few_shot_prompt,
    build_candidate_selection_few_shot_prompt,
    build_candidate_selection_zero_shot_prompt,
)
from src.retrieval.selectors import KNNSelector, truncate_candidate_demo

RESULTS_DIR = Path("results/llm")

# Path fragment for the prompt revision this script builds (src/llm/prompts.py).
# "v2-2026-09-01" -> "promptv2".
_PROMPT_TAG = "prompt" + PROMPT_VERSION.split("-")[0]

# Selectors that retrieve demos per query, as opposed to the fixed `static` block.
# Narrowed to these two on 2026-09-01 at the collaborators' request: both are run
# as plain 2-NN (the two most similar training sources, no pooling and no
# class balancing), so the balanced/wide-pool/MMR/hybrid variants and the Gemini
# embedding arm are no longer part of the run matrix. Their implementations are
# kept in src/retrieval/selectors.py as a record of the earlier sweeps.
DYNAMIC_SELECTORS = {"knn", "target-knn"}

# The axis the two remaining selectors differ on, as a set rather than a repeated
# `== "name"` test: every site that cares (record fields, selector construction,
# the retrieval key a query must carry) reads it, so adding a selector back can't
# leave one site behind.
TARGET_CONTEXT_SELECTORS = {"target-knn"}      # blended source+target key

# Selector -> default-filename tag, for any selector whose file tag must differ
# from a straight slug of its name. Empty by design: it previously mapped
# `balanced-knn` to ..._balanced_knn_eqclass because pre-rename runs (whose
# "balanced" meant today's `wide-pool-knn`) squatted on ..._few_shot_balanced_knn.
# Those runs were renamed to ..._few_shot_wide_pool_knn[_gemma] on 2026-08-18, so
# the equal-split selector now writes the path its own name implies and the
# override is gone. Re-add an entry only to resolve a genuine path collision, not
# to encode a selector's history.
#
# Every other selector is slugified by _selector_file_tag rather than interpolated
# raw. Interpolating raw is what put `target-knn` on disk as
# ..._few_shot_target-knn_... while its own MiniLM baseline was
# ..._few_shot_target_knn_..., i.e. the same setting spelled two ways depending on
# which selector happened to be listed here. Slugging is uniform, so a selector
# added later cannot reintroduce that split.
#
# Filename spelling is no longer what keeps two experiments out of one file --
# _assert_output_compatible does that by checking the config actually recorded in
# the file. Note the record fields `selector`/`variant` keep their hyphens; only
# paths are slugged.
OUTPUT_TAGS: dict[str, str] = {}


def _slug(name: str) -> str:
    """Lowercase, non-alphanumerics collapsed to underscores -- the same rule
    src/embeddings/encoder.py's embedding_tag applies, so every fragment of a
    generated path is spelled one way."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _selector_file_tag(selector: str) -> str:
    tag = OUTPUT_TAGS.get(selector) or _slug(selector)
    # Catches a hand-written OUTPUT_TAGS entry that reintroduces the split this
    # function exists to remove. _slug output can never trip it; a typo'd override
    # can, and would do so on the first dry-run rather than after a paid run.
    assert tag == _slug(tag), f"OUTPUT_TAGS[{selector!r}] = {tag!r} is not a valid path slug"
    return tag


def _default_output(args, data_suffix: str) -> Path:
    if args.prompt_style == "zero-shot":
        style_tag = "zero_shot"
    else:
        style_tag = f"few_shot_{_selector_file_tag(args.selector)}"
    # Non-default embeddings get their own default path for the same reason
    # OUTPUT_TAGS exists: the output file is opened in append mode, so a Gemini
    # rerun of an already-captured setting would otherwise silently append to
    # the MiniLM run's JSONL and produce a file that is two experiments at once.
    emb_tag = ""
    demo_tag = ""
    if args.prompt_style == "few-shot" and args.selector in DYNAMIC_SELECTORS:
        emb_tag = embedding_tag(args.embedding_model, args.embedding_dim)
        # Same reasoning as emb_tag: demos truncated to m targets are a
        # different experiment from the full-list ones, and the flag is
        # otherwise invisible in the path.
        if args.demo_max_candidates > 0:
            demo_tag = f"_demo{args.demo_max_candidates}"
    # The prompt-version tag keeps v2 runs off the v1 paths entirely;
    # _assert_output_compatible is the backstop if an explicit --output collides.
    return (
        RESULTS_DIR
        / f"f2_source_candidate_selection_{args.split}_{args.window}_{style_tag}"
        f"{emb_tag}{demo_tag}_{_PROMPT_TAG}{data_suffix}.jsonl"
    )


def _variant_tag(args) -> str:
    if args.prompt_style == "zero-shot":
        return "zero_shot_select_linked_targets"
    return f"few_shot_select_linked_targets_{args.selector}"


def _selector_fields(args, embedding: dict | None = None) -> dict:
    """The selector-dependent config fields of a prediction record. Shared by
    the success and error record builders so the two can't drift apart.

    `embedding` is the resolved embedding configuration (see _resolve_embedding),
    passed in rather than read off `args` because the true vector width is only
    known once the cache has been loaded -- `--embedding-dim` is None for
    sentence-transformers, whose width the model fixes."""
    dynamic = args.prompt_style == "few-shot" and args.selector in DYNAMIC_SELECTORS
    embedding = embedding or {}
    return {
        # Only the k-NN selectors embed anything; `static` and zero-shot never
        # touch a vector, so recording an encoder for them would imply a
        # dependency the run does not have.
        "embedding_model": embedding.get("model") if dynamic else None,
        "embedding_dim": embedding.get("dim") if dynamic else None,
        "selector": args.selector if args.prompt_style == "few-shot" else None,
        "num_shots": args.num_shots if dynamic else None,
        # How many of a retrieved demo's candidate targets were actually shown.
        # None means "all of them" -- both for `static`/zero-shot, which have no
        # retrieved demo, and for a dynamic run left at the default.
        "demo_max_candidates": (args.demo_max_candidates or None) if dynamic else None,
    }


# Fields that identify *which experiment* a prediction file holds. Two runs
# agreeing on all of these may share a file; disagreeing on any one of them means
# appending would interleave two experiments into a single JSONL that no consumer
# can separate afterwards, because nothing in the records marks where one ended.
_IDENTITY_FIELDS = (
    "model",
    "provider",
    "split",
    "window",
    # The prompt wording and the component input format are as much a part of
    # "which experiment is this" as the model is, and neither is recoverable
    # from the records otherwise -- only the run card keeps the prompt text.
    "prompt_version",
    "prompt_style",
    "variant",
    "selector",
    "num_shots",
    "demo_max_candidates",
    "embedding_model",
    "embedding_dim",
    "temperature",
    # Decision-rule fields, not just retrieval config. They do not change what the
    # model was asked, but they do change the `pred_label` written next to each
    # `pred_score`, and neither appears in the default output path -- so two runs
    # differing only in --threshold would otherwise land in one file whose rows
    # were labelled under two different rules, with nothing marking the boundary
    # and build_results_table.py attributing all of them to whichever came first.
    "threshold",
    "top1_per_source",
)

# Identity fields whose pre-flag value is confidently known rather than merely
# unrecorded, so absence may match that known value instead of counting as a
# schema mismatch. `demo_max_candidates` is absent on every run before
# 2026-09-03, all of which showed a demo's whole candidate list -- exactly what
# None means now. This is the same reasoning `_temp_config` in
# scripts/build_results_table.py applies to `temperature`, and it is deliberately
# per-field: a legacy `static` file still fails on the other absent fields, which
# is the case the presence check exists for.
_KNOWN_LEGACY_VALUES = {"demo_max_candidates": None}


def _assert_output_compatible(output_path: Path, pending: dict) -> None:
    """Refuse to append this run to a file holding a different experiment.

    Output files are opened in append mode, so a default path shared by two
    configs used to mean silent contamination -- the reason selector spelling was
    doing safety work it should not have been. This checks the config recorded in
    the file itself, which covers every axis at once: the same selector at a
    different --num-shots or --demo-order, a different model, a different encoder.

    Presence is compared, not just value: a field absent from the file's schema is
    a different config from the same field present and null (see
    src/eval/run_fingerprint.py), so a legacy file is never silently appended to.
    The exception is _KNOWN_LEGACY_VALUES, the fields whose pre-flag value is
    actually known.
    """
    if not output_path.exists() or output_path.stat().st_size == 0:
        return
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                existing = json.loads(line)
                break
        else:
            return

    mismatches = []
    for field in _IDENTITY_FIELDS:
        in_file = field in existing
        want = pending.get(field)
        if not in_file:
            if field in _KNOWN_LEGACY_VALUES and want == _KNOWN_LEGACY_VALUES[field]:
                continue
            # Absence is a mismatch even when this run's value is None. Every
            # field here is written unconditionally by the current code, so a
            # missing one means the file predates that field -- a different
            # schema, hence a different run config (src/eval/run_fingerprint.py).
            # Skipping the None case let a `static` run append to its own legacy
            # file, whose non-dynamic fields are all None too.
            mismatches.append(
                f"  {field}: file has no such field (predates it), this run has {want!r}"
            )
            continue
        got = existing.get(field)
        if field == "model":
            # The recorded model is whatever the provider echoed back, which can
            # carry a version suffix the --model flag does not (gemini-3.5-flash-lite
            # vs ...-001). Prefix-compatible is the same model; refusing there would
            # block a legitimate --resume.
            if got and want and (str(got).startswith(str(want)) or str(want).startswith(str(got))):
                continue
        if got != want:
            mismatches.append(f"  {field}: file has {got!r}, this run has {want!r}")
    if not mismatches:
        return
    raise SystemExit(
        f"Refusing to write to {output_path}: it already holds a different "
        f"experiment, and this file is opened in append mode.\n"
        + "\n".join(mismatches)
        + "\n\nPass --output <new path> to capture this run separately. Use "
        "--resume only to continue a run with the same config."
    )


def _resolve_embedding(args, data_suffix: str) -> dict:
    """Load the embedding cache this run's selector will retrieve over, and
    return both the vectors and a description of where they came from.

    The description is what makes a MiniLM run and a Gemini run of the same
    selector distinguishable after the fact -- it lands in every prediction
    record (`embedding_model`, `embedding_dim`) and in the run card. Note that
    `dim` is read off the loaded array, not off the flag, so it is the width
    actually used rather than the width requested."""
    default_npy, default_index = default_cache_paths(
        args.embedding_model, args.embedding_dim, data_suffix
    )
    cache_npy = args.embedding_cache_npy or default_npy
    cache_index = args.embedding_cache_index or default_index

    # An API-backed encoder must never be built from here. encode_components
    # would happily start a multi-thousand-call build, and this runs *before*
    # the --dry-run check, so `--dry-run` -- whose entire purpose is to print a
    # prompt without touching a provider -- could kick off the full corpus
    # encode. Local sentence-transformers models are free to build on demand.
    if resolve_backend(args.embedding_model) == "gemini" and not (
        Path(cache_npy).exists() and Path(cache_index).exists()
    ):
        raise SystemExit(
            f"No embedding cache at {cache_npy}. Build it first:\n"
            f"  python scripts/build_embeddings.py --model-name {args.embedding_model}"
            + (f" --output-dim {args.embedding_dim}" if args.embedding_dim else "")
        )

    components = load_components(f"data/raw/components_df{data_suffix}.csv")
    embeddings, index = encode_components(
        components,
        model_name=args.embedding_model,
        cache_npy=cache_npy,
        cache_index=cache_index,
        output_dimensionality=args.embedding_dim,
        task_type=args.embedding_task_type,
    )
    meta = load_cache_meta(cache_npy)
    return {
        "embeddings": embeddings,
        "index": index,
        "model": args.embedding_model,
        "backend": resolve_backend(args.embedding_model),
        "dim": int(embeddings.shape[1]),
        "cache_npy": cache_npy,
        "cache_index": cache_index,
        "task_type": (
            args.embedding_task_type
            if resolve_backend(args.embedding_model) == "gemini"
            else None
        ),
        "cache_provenance": meta.get("provenance"),
    }


def _demonstrations(args, knn_selector, groups, embedding: dict | None = None) -> dict:
    """Describe this run's demonstrations for the run card. For a dynamic
    selector the first query's actual retrieval is captured, which requires
    knn_selector.last_selection to already be populated -- i.e. call this after
    the first prompt has been built."""
    if args.prompt_style == "zero-shot":
        return no_demos_block()
    if knn_selector is None:
        return inline_demos_block("CANDIDATE_SELECTION_FEW_SHOT_EXAMPLES")

    first = next(groups[0].itertuples(index=False))
    return dynamic_demos_block(
        args,
        knn_selector,
        query={
            "doc_id": first.doc_id,
            "src_id": first.src_id,
            "n_candidates": int(len(groups[0])),
        },
        pool_stats={
            "source_split": "train",
            "n_source_groups": len(knn_selector._pool),
            "retrieval_key": (
                "source embedding + mean-pooled candidate-target embeddings"
                if getattr(knn_selector, "use_target_context", False)
                else "source embedding"
            ),
            **_embedding_pool_stats(embedding),
        },
    )


def _embedding_pool_stats(embedding: dict | None) -> dict:
    """Which encoder produced the vectors the selector ranks over. Recorded on
    the card as well as in the prediction records because the card is the only
    place the cache path and task type are kept."""
    if not embedding:
        return {}
    stats = {
        "embedding_model": embedding["model"],
        "embedding_backend": embedding["backend"],
        "embedding_dim": embedding["dim"],
        "embedding_cache": embedding["cache_npy"],
        "embedding_cache_provenance": embedding["cache_provenance"],
    }
    if embedding.get("task_type"):
        stats["embedding_task_type"] = embedding["task_type"]
    return stats


def _eval_set(args, candidates: pd.DataFrame, groups) -> dict:
    # Counted over the selected groups, not the whole parquet -- otherwise a
    # --limit-sources run reports every document in the split alongside pair
    # counts covering only a few of them.
    return eval_set_block(
        split=args.split,
        window=args.window,
        n_documents=len({group["doc_id"].iloc[0] for group in groups}),
        n_units=len(groups),
        unit_name="source groups (one LLM call each)",
        n_pairs=int(sum(len(group) for group in groups)),
        n_positive=int(sum(int((group["label"] == 1).sum()) for group in groups)),
        extra={
            "max_candidates_per_source": args.max_candidates_per_source or "all",
            "source_group_selection": (
                f"--offset-sources {args.offset_sources}, --limit-sources "
                f"{args.limit_sources or 'all'} over the candidate parquet"
            ),
        },
    )


def _load_candidates(split: str, window: str, data_suffix: str) -> pd.DataFrame:
    return pd.read_parquet(f"data/candidates_{split}_{window}{data_suffix}.parquet")


def _load_eval_tables(data_suffix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = pd.read_csv(f"data/raw/edges_df{data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{data_suffix}.csv")
    return edges, doc_stats


def _completed_sources(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    completed_by_source: dict[tuple[str, str], bool] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["doc_id"], record["src_id"])
            completed_by_source[key] = "error" not in record
    return {key for key, completed in completed_by_source.items() if completed}


def _extract_json(content: str) -> dict:
    # Gemma reports its reasoning inline as "<thought>...</thought>answer", so the
    # JSON has to be read out of the tail. No-op for models that don't do this.
    text = strip_thought(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    data = json.loads(text)
    linked_targets = data.get("linked_targets", [])
    if not isinstance(linked_targets, list):
        raise ValueError("linked_targets must be a list")
    confidence_by_target = data.get("confidence_by_target", {})
    if not isinstance(confidence_by_target, dict):
        confidence_by_target = {}
    return {
        "linked_targets": {str(target_id) for target_id in linked_targets},
        "confidence_by_target": {
            str(target_id): max(0.0, min(1.0, float(score)))
            for target_id, score in confidence_by_target.items()
        },
    }


def _records_from_response(
    group: pd.DataFrame, parsed: dict, response: dict, prompt: str, args, embedding: dict | None = None
) -> list[dict]:
    linked_targets = parsed["linked_targets"]
    confidence_by_target = parsed["confidence_by_target"]
    records: list[dict] = []
    timestamp = datetime.now(timezone.utc).isoformat()
    scored_rows: list[tuple] = []
    # Since v2 the prompt shows targets only as 1..n in this exact order (the
    # same `group` the prompt was built from), so the answer is read back by
    # position. The dataset id is still accepted as a fallback: it is never shown
    # any more, but a model that invents or recalls one shouldn't cost a row.
    for index, row in enumerate(group.itertuples(index=False), start=1):
        key = str(index)
        target_id = str(row.tgt_id)
        if key in confidence_by_target:
            pred_score = confidence_by_target[key]
        elif target_id in confidence_by_target:
            pred_score = confidence_by_target[target_id]
        else:
            pred_score = 1.0 if (key in linked_targets or target_id in linked_targets) else 0.0
        pred_label = int(pred_score >= args.threshold)
        scored_rows.append((row, index, pred_score, pred_label))

    if args.top1_per_source:
        positive_indices = [
            i for i, (_, _, _, pred_label) in enumerate(scored_rows) if pred_label == 1
        ]
        if len(positive_indices) > 1:
            keep_index = max(positive_indices, key=lambda i: scored_rows[i][2])
            scored_rows = [
                (row, tgt_index, pred_score, int(i == keep_index))
                for i, (row, tgt_index, pred_score, _) in enumerate(scored_rows)
            ]

    for row, tgt_index, pred_score, pred_label in scored_rows:
        records.append(
            {
                "doc_id": row.doc_id,
                "src_id": row.src_id,
                "tgt_id": row.tgt_id,
                # The anonymized number this target was shown under in the
                # prompt, i.e. how the model referred to it (cf. F3's tgt_index).
                "tgt_index": tgt_index,
                "label": int(row.label),
                "pred_label": pred_label,
                "pred_score": float(pred_score),
                "formulation": "f2_source_candidates",
                "variant": _variant_tag(args),
                "window": args.window,
                "split": args.split,
                "prompt_version": PROMPT_VERSION,
                "model": response.get("model", args.model),
                "provider": args.provider,
                "threshold": float(args.threshold),
                "temperature": args.temperature,
                "prompt_style": args.prompt_style,
                **_selector_fields(args, embedding),
                "top1_per_source": bool(args.top1_per_source),
                "prompt_tokens": int(response.get("prompt_tokens", 0)),
                "completion_tokens": int(response.get("completion_tokens", 0)),
                "thoughts_tokens": int(response.get("thoughts_tokens", 0)),
                "timestamp": timestamp,
                "raw_response": response.get("content", ""),
                "prompt_chars": len(prompt),
            }
        )
    return records


def _error_records(
    group: pd.DataFrame,
    exc: Exception,
    prompt: str,
    args,
    embedding: dict | None = None,
    response: dict | None = None,
) -> list[dict]:
    records: list[dict] = []
    timestamp = datetime.now(timezone.utc).isoformat()
    for tgt_index, row in enumerate(group.itertuples(index=False), start=1):
        records.append(
            {
                "doc_id": row.doc_id,
                "src_id": row.src_id,
                "tgt_id": row.tgt_id,
                "tgt_index": tgt_index,
                "label": int(row.label),
                "pred_label": 0,
                "pred_score": 0.0,
                "formulation": "f2_source_candidates",
                "variant": _variant_tag(args),
                "window": args.window,
                "split": args.split,
                "prompt_version": PROMPT_VERSION,
                "model": args.model,
                "provider": args.provider,
                "threshold": float(args.threshold),
                "temperature": args.temperature,
                "prompt_style": args.prompt_style,
                **_selector_fields(args, embedding),
                "top1_per_source": bool(args.top1_per_source),
                "prompt_tokens": (response or {}).get("prompt_tokens") or 0,
                "completion_tokens": (response or {}).get("completion_tokens") or 0,
                "thoughts_tokens": (response or {}).get("thoughts_tokens") or 0,
                "timestamp": timestamp,
                "raw_response": (response or {}).get("content", ""),
                "prompt_chars": len(prompt),
                "error": str(exc),
            }
        )
    return records


def _write_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _print_metrics(output_path: Path, data_suffix: str) -> None:
    preds = load_predictions(str(output_path))
    if preds.empty:
        print("No predictions written.")
        return
    preds = preds.drop_duplicates(["doc_id", "src_id", "tgt_id"], keep="last")
    preds = preds[preds.get("error").isna()] if "error" in preds.columns else preds
    if preds.empty:
        print("No successful predictions to score; all completed rows contain errors.")
        return
    edges, doc_stats = _load_eval_tables(data_suffix)
    metric = compute_metrics(preds, edges, doc_stats)
    print(
        "Metrics on completed non-error rows: "
        f"precision={metric.precision:.3f} "
        f"recall={metric.recall:.3f} "
        f"coverage={metric.window_coverage:.3f} "
        f"oracle_recall={metric.oracle_recall:.3f} "
        f"macro_f1={metric.f1:.3f} "
        f"n={metric.n_total} "
        f"pos_actual={metric.n_pos_actual} "
        f"pos_pred={metric.n_pos_predicted}"
    )


def _source_groups(candidates: pd.DataFrame, args) -> list[pd.DataFrame]:
    groups = [
        group.sort_values("positional_gap")
        for _, group in candidates.groupby(["doc_id", "src_id"], sort=False)
    ]
    if args.offset_sources:
        groups = groups[args.offset_sources :]
    if args.limit_sources > 0:
        groups = groups[: args.limit_sources]
    if args.max_candidates_per_source > 0:
        groups = [group.head(args.max_candidates_per_source) for group in groups]
    return groups


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["gemini", "groq", "openrouter"], default="gemini")
    parser.add_argument(
        "--data-suffix",
        default="",
        help="Optional suffix for data inputs, e.g. '_ablation' reads *_ablation CSV/parquet files.",
    )
    parser.add_argument("--split", choices=["dev", "test", "train"], default="dev")
    parser.add_argument(
        "--window",
        choices=["wchain", "wsmall", "wlarge"],
        default="wchain",
        help="Candidate window. wchain (whole chain, gap in [-100, 100]) is the only "
        "one the current run matrix uses; wsmall/wlarge remain selectable so the "
        "pre-2026-09-01 runs stay reproducible.",
    )
    parser.add_argument("--limit-sources", type=int, default=20)
    parser.add_argument("--offset-sources", type=int, default=0)
    parser.add_argument(
        "--max-candidates-per-source",
        type=int,
        default=0,
        help="Optional cap per source after sorting by positional_gap. 0 keeps all candidates.",
    )
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "gemini-2.5-flash-lite"))
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature. Omit to use the provider's default instead of a fixed value.",
    )
    parser.add_argument(
        "--api-key-envs",
        default=",".join(DEFAULT_KEY_ENVS),
        help="Comma-separated env var names to rotate through on rate/quota errors (Gemini only).",
    )
    parser.add_argument(
        "--rpm-limit",
        type=int,
        default=int(os.getenv("MAX_REQUESTS_PER_MINUTE", "30")),
        help="Requests per minute PER KEY (the keys sit in separate projects and the "
        "quota is enforced per project, so a 4-key pool serves 4x this). Set it to the "
        "model's published per-key RPM: 30 for gemma-4-26b, 15 for gemini-3.5-flash-lite.",
    )
    parser.add_argument(
        "--tpm-limit",
        type=int,
        default=0,
        help="INPUT tokens per minute PER KEY; 0 disables token-aware scheduling. "
        "This is the binding limit for large-prompt runs: gemma-4-26b's free tier caps "
        "input at 16000 tokens/min/key (quotaId "
        "GenerateContentInputTokensPerModelPerMinute-FreeTier), and only input counts -- "
        "reasoning and output tokens are not charged against it. Set it and the scheduler "
        "reserves each call's estimated input before sending, instead of discovering the "
        "ceiling as a 429.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of in-flight requests. Worth raising only when per-call latency "
        "exceeds the per-key rate interval, which is exactly the reasoning-model case "
        "(Gemma runs 90-250s/call). The per-key RPM and TPM budgets still cap throughput, "
        "so setting this above what the quota can feed just manufactures 429s.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100000,
        help="Output token ceiling. Deliberately generous: a reasoning model whose "
        "thoughts are INLINE (Gemma writes <thought>...</thought>answer) spends this "
        "budget on the reasoning before it ever emits JSON, and a wchain source can "
        "carry up to 78 candidates to reason about and score. A ceiling that truncates "
        "the thought block leaves no JSON at all, which is what earlier Gemma runs hit. "
        "Unused headroom is not billed, so err high.",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Gemini/Gemma thinking token budget. Use 0 for supported models to minimize/disable thinking.",
    )
    parser.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Gemini 3.x thinking level. Use minimal to reduce reasoning tokens when supported.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="OpenRouter only: reasoning level ('none' disables inline CoT).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum confidence_by_target score required to mark a candidate as linked.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero-shot", "few-shot"],
        default="zero-shot",
        help="Zero-shot instructions only, or the same instructions plus few-shot "
        "examples chosen by --selector. Every model gets the same prompt: the compact "
        "variant was removed on 2026-09-01 so the model comparison is fair.",
    )
    parser.add_argument(
        "--selector",
        choices=["static", "knn", "target-knn"],
        default="static",
        help="Demo selection strategy for --prompt-style few-shot. 'static' uses the "
        "curated example block in src/llm/prompts.py; 'knn' retrieves the --num-shots "
        "most similar training sources by source-embedding cosine; 'target-knn' ranks "
        "by a blended source-plus-candidate-target context key instead. Both k-NN "
        "selectors take the nearest demos as they come -- no pooling and no positive/"
        "negative balancing.",
    )
    parser.add_argument(
        "--num-shots",
        type=int,
        default=2,
        help="Number of demos to retrieve per query for either k-NN selector.",
    )
    parser.add_argument(
        "--demo-max-candidates",
        type=int,
        default=0,
        help="Show only this many of each retrieved demo's candidate targets: all "
        "linked ones, then the unlinked ones nearest the source by positional gap. "
        "0 keeps the whole list. A wchain demo otherwise carries ~25 targets (max "
        "77), which is what pushes a 2-shot prompt past Gemma's 16k input-token "
        "quota. Only affects the demos -- use --max-candidates-per-source to cap "
        "the query.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Encoder whose vectors the k-NN selectors rank over. Default is the "
        "sentence-transformers model every captured run so far used. A "
        "'gemini-embedding-*' name goes through the Gemini API instead; build its "
        "cache first with scripts/build_embeddings.py --model-name <name>. Ignored "
        "unless --prompt-style few-shot with a k-NN --selector.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help="Gemini only: Matryoshka output width the cache was built at (defaults "
        "to 768). Must match the cache being read -- it is part of that cache's path.",
    )
    parser.add_argument(
        "--embedding-task-type",
        default=DEFAULT_EMBEDDING_TASK_TYPE,
        help="Gemini only: embedding task type, recorded for provenance. Only used "
        "when this run has to build the cache itself.",
    )
    parser.add_argument(
        "--embedding-cache-npy",
        default=None,
        help="Override the embedding cache path. Defaults to the path derived from "
        "--embedding-model/--embedding-dim; a cache built by a different encoder is "
        "rejected rather than silently used.",
    )
    parser.add_argument("--embedding-cache-index", default=None)
    parser.add_argument(
        "--top1-per-source",
        action="store_true",
        help="After thresholding, keep only the highest-confidence positive target for each source.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the first prompt without calling the model.",
    )
    args = parser.parse_args()

    data_suffix = args.data_suffix
    output_path = Path(args.output) if args.output else _default_output(args, data_suffix)
    candidates = _load_candidates(args.split, args.window, data_suffix)
    groups = _source_groups(candidates, args)
    if not groups:
        raise ValueError("No source groups selected.")

    knn_selector = None
    embedding = None
    if args.prompt_style == "few-shot" and args.selector in DYNAMIC_SELECTORS:
        train_candidates = _load_candidates("train", args.window, data_suffix)
        embedding = _resolve_embedding(args, data_suffix)
        embeddings, index = embedding["embeddings"], embedding["index"]
        print(
            f"Embeddings: {embedding['model']} ({embedding['backend']}), "
            f"dim={embedding['dim']} <- {embedding['cache_npy']}"
        )
        # ensure_balance=False is what "keep the two most similar examples,
        # without pooling or balancing" means: plain top-k by cosine, with no
        # seeded positive/negative and no widened neighbour window.
        knn_selector = KNNSelector(
            train_candidates,
            embeddings,
            index,
            ensure_balance=False,
            use_target_context=(args.selector in TARGET_CONTEXT_SELECTORS),
        )

        def prompt_builder(source_row, candidate_rows):
            query = {"doc_id": source_row.doc_id, "src_id": source_row.src_id}
            if args.selector in TARGET_CONTEXT_SELECTORS:
                query["candidate_tgt_ids"] = [row.tgt_id for row in candidate_rows]
            demos = knn_selector.select(query, args.num_shots)
            # Applied to the selector's output, not its pool: retrieval (which
            # source the demo comes from) stays exactly as it is, only how much
            # of that source is rendered changes.
            if args.demo_max_candidates > 0:
                demos = [
                    truncate_candidate_demo(demo, args.demo_max_candidates)
                    for demo in demos
                ]
            return build_candidate_selection_dynamic_few_shot_prompt(source_row, candidate_rows, demos)

    elif args.prompt_style == "few-shot":
        prompt_builder = build_candidate_selection_few_shot_prompt
    else:
        prompt_builder = build_candidate_selection_zero_shot_prompt

    first_group = groups[0]
    first_prompt = prompt_builder(
        next(first_group.itertuples(index=False)), list(first_group.itertuples(index=False))
    )
    if args.dry_run:
        print("SYSTEM:")
        print(CANDIDATE_SELECTION_SYSTEM)
        print("\nUSER:")
        print(first_prompt)
        if args.prompt_style == "few-shot":
            selector_info = ""
            if args.selector in DYNAMIC_SELECTORS:
                key = (
                    "src+target_context"
                    if args.selector in TARGET_CONTEXT_SELECTORS
                    else "src"
                )
                selector_info = f" (num_shots={args.num_shots}, key={key}, balancing=none)"
            print(f"\nSelector: {args.selector}{selector_info}")
            if embedding:
                print(
                    f"Embeddings: {embedding['model']} ({embedding['backend']}), "
                    f"dim={embedding['dim']} <- {embedding['cache_npy']}"
                )
        print(f"\nSelected source groups: {len(groups)}")
        print(f"Selected candidate pairs: {sum(len(group) for group in groups)}")
        print(f"Output path: {output_path}")
        return

    # Before the run card, which is itself keyed on the output path, and before
    # any API call -- a refusal should cost nothing.
    _assert_output_compatible(
        output_path,
        {
            "model": args.model,
            "provider": args.provider,
            "split": args.split,
            "window": args.window,
            "prompt_version": PROMPT_VERSION,
            "prompt_style": args.prompt_style,
            "variant": _variant_tag(args),
            "temperature": args.temperature,
            # Same casts the record builders apply, so the comparison is against
            # what would actually be written rather than the raw argparse values.
            "threshold": float(args.threshold),
            "top1_per_source": bool(args.top1_per_source),
            **_selector_fields(args, embedding),
        },
    )

    card = start_card(
        output_path,
        formulation="f2_source_candidates",
        args=args,
        eval_set=_eval_set(args, candidates, groups),
        demonstrations=_demonstrations(args, knn_selector, groups, embedding),
        prompt=first_prompt,
        system_prompt=CANDIDATE_SELECTION_SYSTEM,
    )
    print(f"Run card: {card.path}")

    done = _completed_sources(output_path) if args.resume else set()
    client = create_client(
        provider=args.provider,
        model=args.model,
        rpm_limit=args.rpm_limit,
        max_retries=args.max_retries,
        api_key_envs=[name.strip() for name in args.api_key_envs.split(",") if name.strip()],
        tpm_limit=args.tpm_limit or None,
        thinking_budget=args.thinking_budget,
        thinking_level=args.thinking_level,
        reasoning_effort=args.reasoning_effort,
    )

    written_sources = 0
    written_pairs = 0
    skipped_sources = 0
    failed_sources = 0
    prompt_tokens = 0
    completion_tokens = 0
    thoughts_tokens = 0

    pending = []
    for group in groups:
        first = next(group.itertuples(index=False))
        if (first.doc_id, first.src_id) in done:
            skipped_sources += 1
            continue
        pending.append(group)

    def _process(group):
        """One source group -> (records, exhausted, is_error, response).

        Runs on a worker thread; every mutation of shared state is left to the
        main thread as futures complete, so the only thread-safety this needs is
        LLMClient's (its key pool is internally locked).
        """
        first = next(group.itertuples(index=False))
        rows = list(group.itertuples(index=False))
        prompt = prompt_builder(first, rows)
        response = None
        try:
            for attempt in range(2):
                response = client.complete(
                    [{"role": "user", "content": prompt}],
                    system=CANDIDATE_SELECTION_SYSTEM,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                try:
                    parsed = _extract_json(response["content"])
                except Exception:
                    # A truncated/looping reasoning response (empty or
                    # malformed JSON) is a known Gemma failure mode even at
                    # low temperature -- retry once with a fresh sample
                    # before giving up. See PLAN.md's reasoning-models note.
                    if attempt == 0:
                        continue
                    raise
                records = _records_from_response(group, parsed, response, prompt, args, embedding)
                if attempt == 1:
                    for record in records:
                        record["retried_after_failure"] = True
                return records, False, False, response
        except AllKeysExhaustedError as exc:
            return None, True, False, exc
        except Exception as exc:
            # `response` is set whenever the API call itself succeeded and only
            # _extract_json's parsing failed -- keep its content so a malformed
            # JSON response is diagnosable instead of silently discarded.
            return _error_records(group, exc, prompt, args, embedding, response), False, True, response
        return None, False, True, response

    write_lock = threading.Lock()
    exhausted = False
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
            futures = [executor.submit(_process, group) for group in pending]
            try:
                for future in as_completed(futures):
                    records, keys_exhausted, is_error, response = future.result()
                    if keys_exhausted:
                        if not exhausted:
                            exhausted = True
                            print(f"All configured API keys are exhausted (quota/rate limit): {response}")
                            print(f"Stopping early. Progress so far is saved to {output_path}; rerun with --resume once quota resets or more keys are added.")
                            for other in futures:
                                other.cancel()
                        continue
                    if records is None:
                        continue
                    if is_error:
                        failed_sources += 1
                    elif isinstance(response, dict):
                        prompt_tokens += response.get("prompt_tokens") or 0
                        completion_tokens += response.get("completion_tokens") or 0
                        thoughts_tokens += response.get("thoughts_tokens") or 0
                    with write_lock:
                        _write_records(output_path, records)
                    written_sources += 1
                    written_pairs += len(records)
                    if written_sources % 5 == 0:
                        print(
                            f"written_sources={written_sources} "
                            f"written_pairs={written_pairs} "
                            f"skipped_sources={skipped_sources} "
                            f"failed_sources={failed_sources} -> {output_path}"
                        )
            except CancelledError:
                pass
    finally:
        finalize_card(
            card,
            n_calls=written_sources,
            n_source_groups_written=written_sources,
            n_pairs_written=written_pairs,
            n_source_groups_skipped_as_done=skipped_sources,
            n_errors=failed_sources,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thoughts_tokens=thoughts_tokens,
        )

    print(
        "Done. "
        f"written_sources={written_sources} "
        f"written_pairs={written_pairs} "
        f"skipped_sources={skipped_sources} "
        f"output={output_path}"
    )
    _print_metrics(output_path, data_suffix)


if __name__ == "__main__":
    main()
