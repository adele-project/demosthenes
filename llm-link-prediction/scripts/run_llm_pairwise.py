"""Run zero-shot binary pairwise LLM link prediction."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from src.eval.metrics import compute_metrics, load_predictions
from src.eval.run_card import (
    eval_set_block,
    finalize_card,
    no_demos_block,
    start_card,
    static_demos_block,
)
from src.llm.client import DEFAULT_KEY_ENVS, create_client
from src.llm.parsing import strip_thought
from src.llm.prompts import (
    PROMPT_VERSION,
    PAIRWISE_BINARY_SYSTEM,
    build_pairwise_binary_few_shot_prompt,
    build_pairwise_binary_zero_shot_prompt,
    load_demonstrations,
)

RESULTS_DIR = Path("results/llm")


def _variant_file_tag(variant: str) -> str:
    return "zero_shot_binary" if variant == "zero_shot" else "few_shot_binary"


def _variant_record_tag(variant: str) -> str:
    return "zero_shot_binary_structured" if variant == "zero_shot" else "few_shot_binary_structured"


def _default_output(split: str, window: str, data_suffix: str, variant: str) -> Path:
    # The prompt-version tag keeps v2 runs off the v1 paths, which is what stops
    # an append-mode write from mixing two prompt revisions into one file.
    prompt_tag = "prompt" + PROMPT_VERSION.split("-")[0]
    return (
        RESULTS_DIR
        / f"f1_pairwise_{_variant_file_tag(variant)}_{split}_{window}_{prompt_tag}{data_suffix}.jsonl"
    )


def _load_candidates(split: str, window: str, data_suffix: str) -> pd.DataFrame:
    return pd.read_parquet(f"data/candidates_{split}_{window}{data_suffix}.parquet")


def _load_eval_tables(data_suffix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = pd.read_csv(f"data/raw/edges_df{data_suffix}.csv")
    doc_stats = pd.read_csv(f"data/raw/doc_stats{data_suffix}.csv")
    return edges, doc_stats


def _completed_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    done: set[tuple[str, str, str]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("error"):
                continue
            done.add((record["doc_id"], record["src_id"], record["tgt_id"]))
    return done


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
    label = int(data["label"])
    if label not in {0, 1}:
        raise ValueError(f"invalid label: {label!r}")
    confidence = float(data.get("confidence", 1.0 if label == 1 else 0.0))
    confidence = max(0.0, min(1.0, confidence))
    return {"label": label, "confidence": confidence}


def _record_from_response(row, parsed: dict, response: dict, prompt: str, args) -> dict:
    return {
        "doc_id": row.doc_id,
        "src_id": row.src_id,
        "tgt_id": row.tgt_id,
        "label": int(row.label),
        "pred_label": int(parsed["label"]),
        "pred_score": float(parsed["confidence"]),
        "formulation": "f1_pairwise",
        "variant": _variant_record_tag(args.variant),
        "window": args.window,
        "split": args.split,
        "prompt_version": PROMPT_VERSION,
        "model": response.get("model", args.model),
        "provider": args.provider,
        "prompt_tokens": int(response.get("prompt_tokens", 0)),
        "completion_tokens": int(response.get("completion_tokens", 0)),
        "thoughts_tokens": int(response.get("thoughts_tokens", 0)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_response": response.get("content", ""),
        "prompt_chars": len(prompt),
    }


def _error_record(row, exc: Exception, prompt: str, args) -> dict:
    return {
        "doc_id": row.doc_id,
        "src_id": row.src_id,
        "tgt_id": row.tgt_id,
        "label": int(row.label),
        "pred_label": 0,
        "pred_score": 0.0,
        "formulation": "f1_pairwise",
        "variant": _variant_record_tag(args.variant),
        "window": args.window,
        "split": args.split,
        "prompt_version": PROMPT_VERSION,
        "model": args.model,
        "provider": args.provider,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "thoughts_tokens": 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_response": "",
        "prompt_chars": len(prompt),
        "error": str(exc),
    }


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _print_metrics(output_path: Path, data_suffix: str) -> None:
    preds = load_predictions(str(output_path))
    if preds.empty:
        print("No predictions written.")
        return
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


def _pair_selection_note(args) -> str:
    """How the scored pairs were drawn from the candidate parquet -- F1 has
    several sampling modes and none of them is visible in a prediction record."""
    if args.sample_balanced:
        return f"--sample-balanced {args.limit} pairs (50/50 link/no-link), seed {args.sample_seed}"
    if args.sample_random:
        return f"--sample-random {args.limit} pairs, seed {args.sample_seed}"
    if args.limit > 0:
        return f"first {args.limit} rows after --offset {args.offset}"
    return f"all rows after --offset {args.offset}"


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
        "pre-2026-09-01 runs stay reproducible. Note wchain makes F1 expensive: one "
        "call per candidate pair, and wchain has ~4x the pairs of wsmall.",
    )
    parser.add_argument("--variant", choices=["zero_shot", "few_shot"], default="zero_shot")
    parser.add_argument(
        "--demos-path",
        default="data/fewshot_demos_updated.json",
        help="Curated demo snapshot to use when --variant few_shot (see scripts/mine_fewshot_demos.py).",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--sample-balanced",
        action="store_true",
        help="Select an equal number of positive and negative pairs, using --limit as the total.",
    )
    parser.add_argument(
        "--sample-random",
        action="store_true",
        help="Select --limit rows uniformly at random (preserving natural class balance) instead of the first N rows.",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "gemini-2.5-flash-lite"))
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Env var name to read a single API key from, pinning this run to one key.",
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
        help="Requests per minute PER KEY. Note this script passes a single --api-key-env, "
        "so with one key it is also the total.",
    )
    parser.add_argument(
        "--tpm-limit",
        type=int,
        default=0,
        help="INPUT tokens per minute PER KEY; 0 disables token-aware scheduling.",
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
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100000,
        help="Output token ceiling. Deliberately generous: a reasoning model whose "
        "thoughts are INLINE (Gemma writes <thought>...</thought>answer) spends this "
        "budget on the reasoning before it ever emits JSON. A ceiling that truncates "
        "the thought block leaves no JSON at all, which is what earlier Gemma runs hit. "
        "Unused headroom is not billed, so err high.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of in-flight requests. The shared rpm-limit throttle still caps request starts/min, "
        "so this only helps when per-call latency exceeds the RPM interval (e.g. thinking models).",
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
    output_path = (
        Path(args.output) if args.output else _default_output(args.split, args.window, data_suffix, args.variant)
    )

    if args.variant == "few_shot":
        demos = load_demonstrations(args.demos_path)

        def prompt_fn(row):
            return build_pairwise_binary_few_shot_prompt(row, demos)
    else:
        demos = None
        prompt_fn = build_pairwise_binary_zero_shot_prompt

    candidates = _load_candidates(args.split, args.window, data_suffix)
    if args.offset:
        candidates = candidates.iloc[args.offset :]
    if args.sample_balanced:
        if args.limit <= 0:
            raise ValueError("--sample-balanced requires --limit > 0")
        n_pos = args.limit // 2
        n_neg = args.limit - n_pos
        positives = candidates[candidates["label"] == 1]
        negatives = candidates[candidates["label"] == 0]
        if len(positives) < n_pos or len(negatives) < n_neg:
            raise ValueError(
                "Not enough rows for balanced sample: "
                f"need {n_pos} positives/{n_neg} negatives, "
                f"found {len(positives)} positives/{len(negatives)} negatives."
            )
        candidates = pd.concat(
            [
                positives.sample(n=n_pos, random_state=args.sample_seed),
                negatives.sample(n=n_neg, random_state=args.sample_seed),
            ],
            ignore_index=True,
        ).sample(frac=1.0, random_state=args.sample_seed)
    elif args.sample_random:
        if args.limit <= 0:
            raise ValueError("--sample-random requires --limit > 0")
        candidates = candidates.sample(n=min(args.limit, len(candidates)), random_state=args.sample_seed)
    elif args.limit > 0:
        candidates = candidates.head(args.limit)

    if candidates.empty:
        raise ValueError("No candidate pairs selected.")

    first_prompt = prompt_fn(next(candidates.itertuples()))
    if args.dry_run:
        print("SYSTEM:")
        print(PAIRWISE_BINARY_SYSTEM)
        if demos is not None:
            n_pos = sum(int(d["label"]) for d in demos)
            print(
                f"\nDemonstrations: {len(demos)} loaded from {args.demos_path} "
                f"({n_pos} positive, {len(demos) - n_pos} negative)"
            )
        print("\nUSER:")
        print(first_prompt)
        print(f"\nPrompt chars: {len(first_prompt)}")
        print(f"Selected pairs: {len(candidates)}")
        print(f"Output path: {output_path}")
        return

    card = start_card(
        output_path,
        formulation="f1_pairwise",
        args=args,
        eval_set=eval_set_block(
            split=args.split,
            window=args.window,
            n_documents=int(candidates["doc_id"].nunique()),
            n_units=len(candidates),
            unit_name="candidate pairs (one LLM call each)",
            n_pairs=len(candidates),
            n_positive=int((candidates["label"] == 1).sum()),
            extra={"pair_selection": _pair_selection_note(args)},
        ),
        demonstrations=(
            static_demos_block(args.demos_path) if demos is not None else no_demos_block()
        ),
        prompt=first_prompt,
        system_prompt=PAIRWISE_BINARY_SYSTEM,
    )
    print(f"Run card: {card.path}")

    done = _completed_keys(output_path) if args.resume else set()
    client = create_client(
        provider=args.provider,
        model=args.model,
        rpm_limit=args.rpm_limit,
        max_retries=args.max_retries,
        api_key_env=args.api_key_env,
        api_key_envs=[name.strip() for name in args.api_key_envs.split(",") if name.strip()] if args.api_key_envs else None,
        tpm_limit=args.tpm_limit or None,
        thinking_budget=args.thinking_budget,
        thinking_level=args.thinking_level,
        reasoning_effort=args.reasoning_effort,
    )

    rows = [row for row in candidates.itertuples(index=False) if (row.doc_id, row.src_id, row.tgt_id) not in done]
    skipped = len(candidates) - len(rows)

    write_lock = threading.Lock()
    written = 0
    errors = 0
    bar = tqdm(total=len(rows), desc="LLM calls", unit="pair")
    bar.set_postfix(written=written, skipped=skipped, errors=errors)

    def _process(row):
        prompt = prompt_fn(row)
        try:
            response = client.complete(
                [{"role": "user", "content": prompt}],
                system=PAIRWISE_BINARY_SYSTEM,
                max_tokens=args.max_tokens,
            )
            parsed = _extract_json(response["content"])
            return _record_from_response(row, parsed, response, prompt, args), False
        except Exception as exc:
            return _error_record(row, exc, prompt, args), True

    prompt_tokens = 0
    completion_tokens = 0
    thoughts_tokens = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
            futures = [executor.submit(_process, row) for row in rows]
            for future in as_completed(futures):
                record, is_error = future.result()
                if is_error:
                    errors += 1
                else:
                    prompt_tokens += record.get("prompt_tokens") or 0
                    completion_tokens += record.get("completion_tokens") or 0
                    thoughts_tokens += record.get("thoughts_tokens") or 0
                with write_lock:
                    _write_record(output_path, record)
                written += 1
                bar.update(1)
                bar.set_postfix(written=written, skipped=skipped, errors=errors)
                if written % 10 == 0:
                    bar.write(f"progress: written={written} skipped={skipped} errors={errors} -> {output_path}")
    finally:
        # Close the bar before anything else prints, so a traceback or the card
        # path doesn't interleave with a live progress bar.
        bar.close()
        finalize_card(
            card,
            n_calls=written,
            n_pairs_written=written,
            n_pairs_skipped_as_done=skipped,
            n_errors=errors,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thoughts_tokens=thoughts_tokens,
        )

    print(f"Done. written={written} skipped={skipped} errors={errors} output={output_path}")
    _print_metrics(output_path, data_suffix)


if __name__ == "__main__":
    main()
