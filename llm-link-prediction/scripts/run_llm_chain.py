"""Run zero-shot/few-shot F3 chain-reconstruction LLM link prediction.

One LLM call per full argument chain (all its components at once). The model
returns the complete link structure directly as local integer-index pairs --
there is no per-pair confidence score and no threshold step, unlike F1
(pairwise) and F2 (candidate selection).
"""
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
from src.eval.metrics import compute_metrics, load_predictions
from src.eval.run_card import (
    eval_set_block,
    finalize_card,
    no_demos_block,
    start_card,
    static_demos_block,
)
from src.features.build_features import chain_prefix
from src.llm.client import (
    DEFAULT_KEY_ENVS,
    AllKeysExhaustedError,
    create_client,
)
from src.llm.parsing import strip_thought
from src.llm.prompts import (
    CHAIN_RECONSTRUCTION_SYSTEM,
    PROMPT_VERSION,
    build_chain_reconstruction_few_shot_prompt,
    build_chain_reconstruction_zero_shot_prompt,
    load_chain_demonstrations,
)

RESULTS_DIR = Path("results/llm")


def _default_output(split: str, window: str, data_suffix: str, prompt_style: str) -> Path:
    tag = "few_shot" if prompt_style == "few-shot" else "zero_shot"
    # The prompt-version tag keeps v2 runs off the v1 paths, which is what stops
    # an append-mode write from mixing two prompt revisions into one file.
    prompt_tag = "prompt" + PROMPT_VERSION.split("-")[0]
    return (
        RESULTS_DIR
        / f"f3_chain_reconstruction_{tag}_{split}_{window}_{prompt_tag}{data_suffix}.jsonl"
    )


def _load_candidates(split: str, window: str, data_suffix: str) -> pd.DataFrame:
    return pd.read_parquet(f"data/candidates_{split}_{window}{data_suffix}.parquet")


def _load_eval_tables(data_suffix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = pd.read_csv(f"data/raw/edges_df{data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{data_suffix}.csv")
    return edges, doc_stats


def _completed_chains(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    completed_by_chain: dict[tuple[str, str], bool] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["doc_id"], record["chain_prefix"])
            completed_by_chain[key] = "error" not in record
    return {key for key, completed in completed_by_chain.items() if completed}


def _index_by_id(chain_components: pd.DataFrame) -> dict[str, int]:
    """comp_id -> the fake 1..n number the component is shown under in the prompt.

    The prompt hides the dataset ids ("A1bis", "A1ter", ...) because their
    prefixes and suffixes leak chain structure; this mapping is how a prediction
    is read back onto the real components, and it is stored on every record.
    """
    return {comp_id: index for index, comp_id in enumerate(chain_components["comp_id"].tolist(), start=1)}


_BARE_TOKEN_RE = re.compile(r"(?<=[\[,])\s*([0-9]*[A-Za-z][A-Za-z0-9]*)\s*(?=[,\]])")


def _quote_bare_tokens(text: str) -> str:
    """The prompt now shows components only by their fake 1..n number, never by
    their dataset comp_id, so a model has nothing to echo -- but it can still
    invent a bare non-numeric token (e.g. "D18", or a "57bis"-style hybrid
    copied from component text), which breaks JSON parsing since bare
    non-numeric tokens aren't valid JSON values. Quote any bare token containing
    a letter so parsing succeeds; resolution (or rejection as unresolvable) is
    handled afterward in _validate_links via id_to_index."""
    return _BARE_TOKEN_RE.sub(lambda m: f'"{m.group(1)}"', text)


def _extract_links(content: str) -> list:
    # Gemma reports its reasoning inline as "<thought>...</thought>answer", so the
    # JSON has to be read out of the tail. No-op for models that don't do this.
    text = strip_thought(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    text = _quote_bare_tokens(text)
    data = json.loads(text)
    raw_links = data.get("links", [])
    if not isinstance(raw_links, list):
        raise ValueError("links must be a list")
    return raw_links


def _resolve_index(value, id_to_index: dict[str, int]) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lstrip("-").isdigit():
            return int(stripped)
        return id_to_index.get(stripped)
    return None


def _validate_links(
    raw_links: list, n_components: int, id_to_index: dict[str, int] | None = None
) -> tuple[set[tuple[int, int]], int, int]:
    """Returns (valid_pairs, n_invalid, n_duplicate).

    valid_pairs: 1-indexed (source_index, target_index) pairs, both in
    [1, n_components], source != target. Each entry is normally two
    integers, but a bare component id is also accepted and resolved via
    id_to_index (see _quote_bare_tokens). Malformed/unresolvable/
    out-of-range/self-loop entries are dropped and counted as n_invalid;
    otherwise-valid repeats are counted as n_duplicate.
    """
    valid: set[tuple[int, int]] = set()
    n_invalid = 0
    n_duplicate = 0
    id_to_index = id_to_index or {}
    for item in raw_links:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            n_invalid += 1
            continue
        i = _resolve_index(item[0], id_to_index)
        j = _resolve_index(item[1], id_to_index)
        if i is None or j is None:
            n_invalid += 1
            continue
        if not (1 <= i <= n_components) or not (1 <= j <= n_components) or i == j:
            n_invalid += 1
            continue
        if (i, j) in valid:
            n_duplicate += 1
            continue
        valid.add((i, j))
    return valid, n_invalid, n_duplicate


def _records_from_response(
    doc_id: str,
    prefix: str,
    chain_components: pd.DataFrame,
    cand_group: pd.DataFrame,
    valid_pairs: set[tuple[int, int]],
    n_links_raw: int,
    n_links_invalid: int,
    n_links_duplicate: int,
    response: dict,
    prompt: str,
    args,
) -> list[dict]:
    comp_ids = chain_components["comp_id"].tolist()
    index_by_id = _index_by_id(chain_components)
    predicted_edges = {(comp_ids[i - 1], comp_ids[j - 1]) for i, j in valid_pairs}
    timestamp = datetime.now(timezone.utc).isoformat()
    variant = "few_shot_chain_links" if args.prompt_style == "few-shot" else "zero_shot_chain_links"
    records: list[dict] = []
    for row in cand_group.itertuples(index=False):
        pred_label = int((row.src_id, row.tgt_id) in predicted_edges)
        records.append(
            {
                "doc_id": doc_id,
                "src_id": row.src_id,
                "tgt_id": row.tgt_id,
                "src_index": index_by_id.get(row.src_id),
                "tgt_index": index_by_id.get(row.tgt_id),
                "label": int(row.label),
                "pred_label": pred_label,
                "pred_score": float(pred_label),
                "formulation": "f3_chain_reconstruction",
                "variant": variant,
                "window": args.window,
                "split": args.split,
                "prompt_version": PROMPT_VERSION,
                "model": response.get("model", args.model),
                "provider": args.provider,
                "prompt_style": args.prompt_style,
                "temperature": args.temperature,
                "max_chain_size": args.max_chain_size,
                "chain_id": f"{doc_id}::{prefix}",
                "chain_prefix": prefix,
                "n_components": len(comp_ids),
                "n_links_raw": n_links_raw,
                "n_links_predicted": len(valid_pairs),
                "n_links_invalid": n_links_invalid,
                "n_links_duplicate": n_links_duplicate,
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
    doc_id: str,
    prefix: str,
    chain_components: pd.DataFrame,
    cand_group: pd.DataFrame,
    exc: Exception | str,
    prompt: str,
    args,
) -> list[dict]:
    n_components = len(chain_components)
    index_by_id = _index_by_id(chain_components)
    timestamp = datetime.now(timezone.utc).isoformat()
    variant = "few_shot_chain_links" if args.prompt_style == "few-shot" else "zero_shot_chain_links"
    records: list[dict] = []
    for row in cand_group.itertuples(index=False):
        records.append(
            {
                "doc_id": doc_id,
                "src_id": row.src_id,
                "tgt_id": row.tgt_id,
                "src_index": index_by_id.get(row.src_id),
                "tgt_index": index_by_id.get(row.tgt_id),
                "label": int(row.label),
                "pred_label": 0,
                "pred_score": 0.0,
                "formulation": "f3_chain_reconstruction",
                "variant": variant,
                "window": args.window,
                "split": args.split,
                "prompt_version": PROMPT_VERSION,
                "model": args.model,
                "provider": args.provider,
                "prompt_style": args.prompt_style,
                "temperature": args.temperature,
                "max_chain_size": args.max_chain_size,
                "chain_id": f"{doc_id}::{prefix}",
                "chain_prefix": prefix,
                "n_components": n_components,
                "n_links_raw": 0,
                "n_links_predicted": 0,
                "n_links_invalid": 0,
                "n_links_duplicate": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "thoughts_tokens": 0,
                "timestamp": timestamp,
                "raw_response": "",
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


def _chain_groups(components: pd.DataFrame, candidates: pd.DataFrame, args) -> list[dict]:
    components = components.assign(chain_prefix=components["comp_id"].map(chain_prefix))
    candidates = candidates.assign(chain_prefix=candidates["src_id"].map(chain_prefix))
    component_groups = {
        key: group.sort_values("doc_position")
        for key, group in components.groupby(["doc_id", "chain_prefix"], sort=False)
    }

    groups = []
    for (doc_id, prefix), cand_group in candidates.groupby(["doc_id", "chain_prefix"], sort=False):
        chain_components = component_groups.get((doc_id, prefix))
        if chain_components is None or chain_components.empty:
            continue
        groups.append(
            {"doc_id": doc_id, "chain_prefix": prefix, "candidates": cand_group, "components": chain_components}
        )
    if args.offset_chains:
        groups = groups[args.offset_chains :]
    if args.limit_chains > 0:
        groups = groups[: args.limit_chains]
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
    parser.add_argument("--window", choices=["wchain"], default="wchain")
    parser.add_argument("--limit-chains", type=int, default=20)
    parser.add_argument("--offset-chains", type=int, default=0)
    parser.add_argument(
        "--max-chain-size",
        type=int,
        default=90,
        help="Chains with more components than this are skipped (not chunked) and recorded as errors.",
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
        help="Requests per minute PER KEY (quota is enforced per project and the keys sit "
        "in separate projects, so a 4-key pool serves 4x this).",
    )
    parser.add_argument(
        "--tpm-limit",
        type=int,
        default=0,
        help="INPUT tokens per minute PER KEY; 0 disables token-aware scheduling. "
        "gemma-4-26b's free tier caps input at 16000 tokens/min/key, and only input "
        "counts against it -- reasoning and output tokens are free of this quota.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of in-flight requests. Worth raising only when per-call latency "
        "exceeds the per-key rate interval (the reasoning-model case).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200000,
        help="The largest real chain has ~85 gold edges, and a reasoning model whose "
        "thoughts are INLINE (Gemma) spends this same budget on reasoning over up to 79 "
        "components before emitting any JSON. Unused headroom is not billed, so err high.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero-shot", "few-shot"],
        default="zero-shot",
        help="Use the plain chain-reconstruction prompt or prepend worked full-chain examples.",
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
    parser.add_argument("--demos-path", default="data/fewshot_chain_demos.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the first prompt without calling the model.",
    )
    args = parser.parse_args()

    data_suffix = args.data_suffix
    output_path = (
        Path(args.output)
        if args.output
        else _default_output(args.split, args.window, data_suffix, args.prompt_style)
    )
    components = load_components(f"data/raw/components_df{data_suffix}.csv")
    candidates = _load_candidates(args.split, args.window, data_suffix)
    groups = _chain_groups(components, candidates, args)
    if not groups:
        raise ValueError("No chain groups selected.")

    demos = load_chain_demonstrations(args.demos_path) if args.prompt_style == "few-shot" else None
    if args.prompt_style == "few-shot":
        prompt_builder = lambda rows: build_chain_reconstruction_few_shot_prompt(rows, demos)  # noqa: E731
    else:
        prompt_builder = build_chain_reconstruction_zero_shot_prompt

    first_group = groups[0]
    first_chain_rows = list(first_group["components"].itertuples(index=False))
    first_prompt = prompt_builder(first_chain_rows)
    if args.dry_run:
        print("SYSTEM:")
        print(CHAIN_RECONSTRUCTION_SYSTEM)
        print("\nUSER:")
        print(first_prompt)
        print(f"\nSelected chain groups: {len(groups)}")
        print(f"Selected candidate pairs: {sum(len(group['candidates']) for group in groups)}")
        print(f"Output path: {output_path}")
        return

    chain_sizes = sorted(len(group["components"]) for group in groups)
    card = start_card(
        output_path,
        formulation="f3_chain_reconstruction",
        args=args,
        eval_set=eval_set_block(
            split=args.split,
            window=args.window,
            # Over the selected chains, not the whole parquet -- a --limit-chains
            # run must not claim documents it never touched.
            n_documents=len({group["doc_id"] for group in groups}),
            n_units=len(groups),
            unit_name="chains (one LLM call each)",
            n_pairs=int(sum(len(group["candidates"]) for group in groups)),
            n_positive=int(sum(int((group["candidates"]["label"] == 1).sum()) for group in groups)),
            extra={
                "chain_components_min_max": [chain_sizes[0], chain_sizes[-1]],
                # The prompt shows fake 1..n numbers instead of dataset comp_ids;
                # this is the mapping for the chain whose prompt is stored below.
                "first_chain_component_numbering": ", ".join(
                    f"{index}={comp_id}" for comp_id, index in _index_by_id(first_group["components"]).items()
                ),
                "chain_selection": (
                    f"--offset-chains {args.offset_chains}, --limit-chains "
                    f"{args.limit_chains or 'all'}; chains over --max-chain-size "
                    f"{args.max_chain_size} are recorded as errors, not called"
                ),
            },
        ),
        demonstrations=(
            static_demos_block(args.demos_path) if demos is not None else no_demos_block()
        ),
        prompt=first_prompt,
        system_prompt=CHAIN_RECONSTRUCTION_SYSTEM,
    )
    print(f"Run card: {card.path}")

    done = _completed_chains(output_path) if args.resume else set()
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

    written_chains = 0
    written_pairs = 0
    skipped_chains = 0
    size_skipped_chains = 0
    failed_chains = 0
    prompt_tokens = 0
    completion_tokens = 0
    thoughts_tokens = 0
    pending = []
    for group in groups:
        if (group["doc_id"], group["chain_prefix"]) in done:
            skipped_chains += 1
            continue
        if len(group["components"]) > args.max_chain_size:
            n_components = len(group["components"])
            _write_records(
                output_path,
                _error_records(
                    group["doc_id"],
                    group["chain_prefix"],
                    group["components"],
                    group["candidates"],
                    f"chain_too_large: n_components={n_components} > max_chain_size={args.max_chain_size}",
                    "",
                    args,
                ),
            )
            size_skipped_chains += 1
            continue
        pending.append(group)

    def _process(group):
        """One chain -> (records, exhausted, is_error, response). Runs on a worker
        thread; all shared-state mutation is deferred to the main thread."""
        doc_id = group["doc_id"]
        prefix = group["chain_prefix"]
        chain_components = group["components"]
        cand_group = group["candidates"]
        n_components = len(chain_components)
        chain_rows = list(chain_components.itertuples(index=False))
        prompt = prompt_builder(chain_rows)
        try:
            for attempt in range(2):
                response = client.complete(
                    [{"role": "user", "content": prompt}],
                    system=CHAIN_RECONSTRUCTION_SYSTEM,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                try:
                    raw_links = _extract_links(response["content"])
                except Exception:
                    # A truncated/looping reasoning response (empty or
                    # malformed JSON) is a known Gemma failure mode even at
                    # low temperature -- retry once with a fresh sample
                    # before giving up. See PLAN.md's reasoning-models note.
                    if attempt == 0:
                        continue
                    raise
                id_to_index = _index_by_id(chain_components)
                valid_pairs, n_invalid, n_duplicate = _validate_links(raw_links, n_components, id_to_index)
                records = _records_from_response(
                    doc_id,
                    prefix,
                    chain_components,
                    cand_group,
                    valid_pairs,
                    len(raw_links),
                    n_invalid,
                    n_duplicate,
                    response,
                    prompt,
                    args,
                )
                if attempt == 1:
                    for record in records:
                        record["retried_after_failure"] = True
                return records, False, False, response
        except AllKeysExhaustedError as exc:
            return None, True, False, exc
        except Exception as exc:
            return _error_records(doc_id, prefix, chain_components, cand_group, exc, prompt, args), False, True, None
        return None, False, True, None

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
                            print(
                                f"Stopping early. Progress so far is saved to {output_path}; "
                                "rerun with --resume once quota resets or more keys are added."
                            )
                            for other in futures:
                                other.cancel()
                        continue
                    if records is None:
                        continue
                    if is_error:
                        failed_chains += 1
                    elif isinstance(response, dict):
                        prompt_tokens += response.get("prompt_tokens") or 0
                        completion_tokens += response.get("completion_tokens") or 0
                        thoughts_tokens += response.get("thoughts_tokens") or 0
                    with write_lock:
                        _write_records(output_path, records)
                    written_chains += 1
                    written_pairs += len(records)
                    if written_chains % 5 == 0:
                        print(
                            f"written_chains={written_chains} "
                            f"written_pairs={written_pairs} "
                            f"skipped_chains={skipped_chains} "
                            f"size_skipped_chains={size_skipped_chains} -> {output_path}"
                        )
            except CancelledError:
                pass
    finally:
        finalize_card(
            card,
            n_calls=written_chains,
            n_chains_written=written_chains,
            n_pairs_written=written_pairs,
            n_chains_skipped_as_done=skipped_chains,
            n_chains_over_max_size=size_skipped_chains,
            n_errors=failed_chains,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thoughts_tokens=thoughts_tokens,
        )

    print(
        "Done. "
        f"written_chains={written_chains} "
        f"written_pairs={written_pairs} "
        f"skipped_chains={skipped_chains} "
        f"size_skipped_chains={size_skipped_chains} "
        f"output={output_path}"
    )
    _print_metrics(output_path, data_suffix)


if __name__ == "__main__":
    main()
