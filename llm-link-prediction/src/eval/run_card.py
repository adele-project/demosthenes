"""Run cards: one self-describing Markdown file per experiment.

A prediction file (`results/llm/*.jsonl`) repeats a run's config on every row but
records nothing about *how* the run was produced -- not the prompt text (only
`prompt_chars`), not the command, not `max_tokens`, not `--demos-path`, not the
thinking level, not which demonstrations a dynamic selector actually retrieved.
`scripts/backfill_runcards.py` exists only because that information had to be
brute-forced back out of git history after the fact, and it cannot recover
everything.

Every run script therefore writes a run card as an automatic side effect:

    results/runcards/<same stem as the predictions file>.md

The card is one file, readable by hand, whose *first fenced ```json block* holds
the machine-readable half (parsed by `read_card`, used by
`scripts/build_results_table.py`). Everything below that block is prose rendered
deterministically from the same data, so the two halves cannot disagree.

Usage from a run script -- `start_card` before the first API call so an
interrupted run still leaves a card, `finalize_card` in a `finally` so a partial
run still records its counts:

    card = start_card(output_path, formulation="f2_source_candidates", args=args, ...)
    try:
        ...
    finally:
        finalize_card(card, n_calls=..., n_errors=...)

Re-invocations against the same output file (`--resume`, `--offset*` chunking)
append to the card's `segments` list rather than overwriting it, so a run split
across several commands keeps every command it took.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.llm.prompts import PROMPT_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

RUNCARDS_DIR = Path("results/runcards")

CARD_VERSION = 1

# Value written for a field that genuinely was not captured at run time, rather
# than one that was captured as null. Backfilled cards use it heavily; live cards
# should never need it. Mirrors the honesty rule in diary/GUIDELINES.md.
NOT_RECORDED = "not recorded"

# (name, backward gap, forward gap) -- must stay in step with scripts/build_candidates.py.
WINDOW_GAPS = {
    "wsmall": (-3, 7),
    "wlarge": (-6, 14),
    "wchain": (-100, 100),
}

WINDOW_NOTES = {
    "wchain": "whole chains -- the window is wide enough that every component of a chain is a candidate",
}


# --------------------------------------------------------------------------
# Prose templates
# --------------------------------------------------------------------------

def _f1_setting(args) -> str:
    lines = [
        "Pairwise binary classification (F1). Every candidate (source, target) pair is "
        "scored in its own LLM call: the model sees the two argument components and "
        "answers whether a direct argumentative link runs from source to target, "
        "returning a yes/no label together with a confidence score in [0,1]. "
        "The predicted label is the model's own yes/no answer, so there is no "
        "threshold to tune at prediction time.",
        "One LLM call per candidate pair.",
    ]
    return "\n\n".join(lines)


def _f2_setting(args) -> str:
    threshold = getattr(args, "threshold", NOT_RECORDED)
    lines = [
        "Candidate selection (F2). For each source component the model receives the "
        "source together with ALL of its candidate targets in the window in a single "
        "call, and returns a confidence in [0,1] for every candidate as a "
        "`confidence_by_target` map. A candidate is predicted as a link when its "
        f"confidence is >= the decision threshold ({threshold}).",
        "One LLM call per source component, not per pair. Every candidate of that "
        "source is scored by that one call.",
    ]
    if getattr(args, "top1_per_source", False):
        lines.append(
            "`--top1-per-source` is on: after thresholding, only the single "
            "highest-confidence positive per source is kept as a link and any other "
            "positives for that source are demoted to no-link."
        )
    return "\n\n".join(lines)


def _f3_setting(args) -> str:
    lines = [
        "Chain reconstruction (F3). One LLM call per argument chain: the model sees "
        "every component of the chain in document order and returns the complete set "
        "of links between them in one answer. The returned link list is then exploded "
        "into pairs; any candidate pair the model did not name is an implicit no-link.",
        "There is no independent confidence score in this formulation -- `pred_score` "
        "always equals `pred_label`, so a threshold sweep is not meaningful here.",
        "Returned links naming a component outside the chain are counted as invalid "
        "and dropped, and repeated links are counted as duplicates and collapsed "
        "(`n_links_invalid` / `n_links_duplicate` on every record).",
    ]
    max_chain_size = getattr(args, "max_chain_size", None)
    if max_chain_size:
        lines.append(f"Chains longer than {max_chain_size} components are skipped (`--max-chain-size`).")
    return "\n\n".join(lines)


def _baseline_setting(args) -> str:
    tier = getattr(args, "tier", NOT_RECORDED)
    return (
        f"Classical (non-LLM) baseline, tier `{tier}`. Every candidate pair in the "
        "window is scored by a model fitted on the training split -- no LLM is "
        "involved and no prompt exists. Each model emits a score in [0,1] per pair, "
        "and the reported operating point applies a decision threshold from the "
        "sweep grid below."
    )


SETTING_BUILDERS = {
    "f1_pairwise": _f1_setting,
    "f2_source_candidates": _f2_setting,
    "f3_chain_reconstruction": _f3_setting,
    "baseline": _baseline_setting,
}


# How each dynamic selector picks its neighbours. Keyed by the --selector value.
SELECTOR_DESCRIPTIONS = {
    "knn": (
        "Nearest neighbours by cosine similarity between the **source component's** "
        "sentence embedding and the source embedding of each pool entry: the k most "
        "similar pool entries, taken as they come. No pooling and no positive/negative "
        "balancing (`ensure_balance=False`), so the demo set's label composition is "
        "whatever the similarity ranking gives. **Runs before 2026-09-01 differ:** they "
        "balanced the top `k+5` neighbours by seeding the most similar pool entry with "
        "at least one gold link and the most similar with none, then filling the rest "
        "in similarity order."
    ),
    "balanced-knn": (
        "Same source-embedding cosine retrieval as `knn`, but the retrieved set is "
        "balanced by *label composition* rather than merely seeded with one demo of "
        "each class: for k shots it takes the `ceil(k/2)` nearest pool entries that "
        "have at least one gold link and the `floor(k/2)` nearest that have none, so "
        "`--num-shots 4` is always 2 positive and 2 negative demos. Each class is "
        "ranked over the whole pool with no similarity window, so a quota is met even "
        "where that class is rare near the query; if one class runs out entirely the "
        "shortfall is backfilled from the other in similarity order. The chosen demos "
        "are finally re-sorted by descending similarity."
    ),
    "balanced-target-knn": (
        "`target-knn`'s retrieval key with `balanced-knn`'s label composition: pool "
        "entries are ranked by cosine similarity on the blended source-plus-mean-pooled-"
        "candidate-target key, and the retrieved set is then fixed at `ceil(k/2)` "
        "entries that have at least one gold link and `floor(k/2)` that have none, each "
        "the nearest of its class over the whole pool. The two choices are independent: "
        "the key decides *which* neighbours are near, the split decides *how many of "
        "each class* are shown. Chosen demos are re-sorted by descending similarity."
    ),
    "wide-pool-knn": (
        "Same source-embedding cosine retrieval and same positive/negative seeding as "
        "`knn`, but the balancing window is `--balance-pool-size` neighbours instead "
        "of the default `k+5`, so the negative demo may be drawn from further down "
        "the similarity ranking. This is what `--selector balanced-knn` meant before "
        "2026-08-15; runs from before then record `selector=balanced-knn` and have no "
        "`n_pos_shots` field."
    ),
    "target-knn": (
        "Cosine similarity on a **blended key**: the query's source embedding "
        "concatenated with the mean-pooled embedding of that query's own candidate "
        "targets, both L2-normalised before and after concatenation (equivalent to an "
        "unweighted average of the source-similarity and target-context similarity). "
        "Pool entries are keyed the same way using their own candidate targets. "
        "Mean-pooling uses all candidate targets, not just the linked ones, so no gold "
        "label leaks into the retrieval key. Balancing is identical to `knn` -- i.e. "
        "none since 2026-09-01, seeded one-of-each before that date."
    ),
    "mmr-knn": (
        "Source-embedding cosine retrieval restricted to the top `--mmr-pool-size` "
        "neighbours, then reranked by maximal marginal relevance: each next demo "
        "maximises `lambda * sim(query) - (1 - lambda) * max sim(already chosen)`, so "
        "demos are penalised for resembling each other. When k >= 2 the rerank is "
        "seeded with one pool entry that has a link and one that has none."
    ),
    "hybrid-knn": (
        "Source-embedding cosine retrieval restricted to the top "
        "`--hybrid-pool-size` neighbours, then rescored as "
        "`text_weight * cosine + (1 - text_weight) * structural_similarity`, where "
        "structural similarity is the mean of seven signals comparing the query and "
        "the pool entry: source tag type match, source claim-type match, number of "
        "candidates, Jaccard overlap of target tag types, mean and max absolute "
        "positional gap, and the fraction of forward-pointing candidates."
    ),
}

# The answer to "4-NN, but the nearest source has 6 links -- which 4 do you take?".
# Stated on every dynamic-selector card because it is the single most confusable
# part of the setup.
DEMO_GRANULARITY_NOTE = (
    "**Granularity -- what a \"shot\" is.** Shots are *source components*, not links. "
    "The demonstration pool has one entry per (doc_id, src_id) group of the training "
    "candidate set, and each entry is keyed by the embedding of its source component "
    "alone. When a source is selected as a demo it contributes **all** of its "
    "candidate targets in the window to the prompt, each one labelled -- there is no "
    "cap, no top-n truncation, and no subsampling of links. So `--num-shots 4` means "
    "four source components, and if those four have 6, 3, 5 and 2 candidate targets "
    "the prompt shows 16 labelled pairs. Demo confidences shown to the model are "
    "fixed placeholders (0.9 for a gold link, 0.1 otherwise), since gold labels are "
    "binary and the demo only needs to teach the answer shape."
)

# Replaces the "no cap, no top-n truncation" half of the note above whenever
# --demo-max-candidates is in force, which makes that claim false.
DEMO_TRUNCATION_NOTE = (
    "**Granularity -- what a \"shot\" is.** Shots are *source components*, not links. "
    "The demonstration pool has one entry per (doc_id, src_id) group of the training "
    "candidate set, and each entry is keyed by the embedding of its source component "
    "alone. **This run caps what each demo shows** (`--demo-max-candidates {n}`): a "
    "selected source contributes at most {n} of its candidate targets -- every one "
    "with a gold link, then the unlinked ones nearest it by positional gap -- rendered "
    "in document order and renumbered `TARGET id: 1..{n}`. Retrieval is unaffected: "
    "the selector still ranks pool entries on their full candidate lists, so this "
    "changes how much of a demo is shown, not which demo is chosen. Demo confidences "
    "are fixed placeholders (0.9 for a gold link, 0.1 otherwise), since gold labels "
    "are binary and the demo only needs to teach the answer shape."
)


# --------------------------------------------------------------------------
# Provenance helpers
# --------------------------------------------------------------------------

def _git(*cmd: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *cmd],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=str(Path(__file__).resolve().parent.parent.parent),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_provenance() -> dict:
    """HEAD commit, working-tree cleanliness, and the committed blob SHA of
    src/llm/prompts.py -- the last of which pins the exact prompt code a run used
    even if HEAD later moves. Degrades to "unavailable" outside a git checkout."""
    commit = _git("rev-parse", "--short", "HEAD")
    if commit is None:
        return {"commit": "unavailable", "dirty": None, "prompts_py_blob": "unavailable"}
    status = _git("status", "--porcelain")
    blob = _git("rev-parse", "HEAD:src/llm/prompts.py")
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "prompts_py_blob": (blob or "unavailable")[:12],
    }


def sha256_file(path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value):
    """argparse values are plain, but Path and numpy scalars sneak in."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return str(value)


def current_command() -> str:
    return "python " + shlex.join(sys.argv)


# --------------------------------------------------------------------------
# Section builders the run scripts call
# --------------------------------------------------------------------------

def eval_set_block(
    *,
    split: str,
    window: str,
    n_documents: int | None = None,
    n_pairs: int | None = None,
    n_positive: int | None = None,
    n_units: int | None = None,
    unit_name: str = "source groups",
    extra: dict | None = None,
) -> dict:
    """Describe what the run was evaluated on. `n_units` is whatever the run
    iterates over -- source groups for F2, chains for F3, pairs for F1."""
    gaps = WINDOW_GAPS.get(window)
    block = {
        "split": split,
        "window": window,
        # Omitted rather than "not recorded" when several windows ran in one
        # invocation (--window both) -- the per-window breakdown covers that case.
        "positional_gap_range": list(gaps) if gaps else None,
        "window_note": WINDOW_NOTES.get(window),
        "n_documents": n_documents,
        "n_units": n_units,
        "unit_name": unit_name if n_units is not None else None,
        "n_candidate_pairs": n_pairs,
        "n_positive_pairs": n_positive,
    }
    if extra:
        block.update(extra)
    return {key: value for key, value in block.items() if value is not None}


def model_block(args, *, provider_default_note: bool = True) -> dict:
    """Model and inference settings, including the ones no prediction record
    keeps (`max_tokens`, thinking budget/level). API key env var *names* only --
    never their values."""
    temperature = getattr(args, "temperature", "__missing__")
    block = {
        "model": getattr(args, "model", NOT_RECORDED),
        "provider": getattr(args, "provider", NOT_RECORDED),
        "max_tokens": getattr(args, "max_tokens", NOT_RECORDED),
    }
    if temperature != "__missing__":
        block["temperature"] = temperature
        if temperature is None and provider_default_note:
            block["temperature_note"] = "not passed -- provider default"
    for flag in (
        "thinking_budget",
        "thinking_level",
        "rpm_limit",
        "tpm_limit",
        "max_retries",
        "concurrency",
    ):
        if hasattr(args, flag):
            block[flag] = getattr(args, flag)
    key_envs = getattr(args, "api_key_envs", None) or getattr(args, "api_key_env", None)
    if key_envs:
        block["api_key_env_vars"] = [name.strip() for name in str(key_envs).split(",") if name.strip()]
    return block


def no_demos_block(reason: str = "zero-shot prompt -- the model sees no worked examples") -> dict:
    return {"mode": "none", "reason": reason}


def static_demos_block(path, *, note: str | None = None) -> dict:
    """Fixed demonstrations read from a JSON file. Both data/fewshot_demos.json
    and data/fewshot_chain_demos.json already carry their own `source` /
    `mined_with` provenance, so the origin of the examples is quoted from the
    file rather than restated here."""
    path = Path(path)
    block: dict = {
        "mode": "static",
        "path": str(path),
        "sha256": sha256_file(path),
    }
    if note:
        block["note"] = note
    if not path.exists():
        block["error"] = f"{path} not found at card-writing time"
        return block
    payload = json.loads(path.read_text(encoding="utf-8"))
    demos = payload.get("demos", [])
    block["n_demos"] = len(demos)
    block["origin"] = {
        "split": payload.get("source", NOT_RECORDED),
        "mined_with": payload.get("mined_with", NOT_RECORDED),
        "window": payload.get("window"),
    }
    block["origin"] = {k: v for k, v in block["origin"].items() if v is not None}
    identified = []
    for demo in demos:
        if "chain_prefix" in demo:
            identified.append(
                {
                    "doc_id": demo.get("doc_id"),
                    "chain_prefix": demo.get("chain_prefix"),
                    "n_components": demo.get("n_components"),
                    "n_links": demo.get("n_links"),
                    "link_type_counts": demo.get("link_type_counts"),
                }
            )
        else:
            identified.append(
                {
                    "doc_id": demo.get("doc_id"),
                    "src_id": demo.get("src_id"),
                    "tgt_id": demo.get("tgt_id"),
                    "label": demo.get("label"),
                    "link_type": demo.get("link_type"),
                }
            )
    block["demos"] = identified
    return block


def inline_demos_block(constant_name: str, *, n_demos: int | None = None, note: str | None = None) -> dict:
    """Fixed demonstrations written literally into `src/llm/prompts.py` as a
    module constant (F2's static and compact few-shot blocks), as opposed to
    mined into a JSON file. Their exact text is pinned by the `prompts_py_blob`
    SHA in this card's git provenance, and appears verbatim in the prompt below."""
    block = {
        "mode": "static_inline",
        "constant": constant_name,
        "defined_in": "src/llm/prompts.py",
        "n_demos": n_demos if n_demos is not None else NOT_RECORDED,
        "origin": (
            "Hand-written into src/llm/prompts.py rather than mined from a split by a "
            "script, so there is no demos file or mining command to cite. The exact "
            "wording used by this run is pinned by the prompts.py blob SHA above and "
            "reproduced verbatim in the prompt section below; `git log -p -- "
            "src/llm/prompts.py` gives their full history."
        ),
    }
    if note:
        block["note"] = note
    return block


def dynamic_demos_block(args, selector, *, query: dict | None = None, pool_stats: dict | None = None) -> dict:
    """Retrieved demonstrations, plus the worked example for the run's first
    query. `selector.last_selection` is populated by the selector's own
    `select()` call (see src/retrieval/selectors.py)."""
    name = getattr(args, "selector", NOT_RECORDED)
    block: dict = {
        "mode": "dynamic",
        "selector": name,
        "num_shots": getattr(args, "num_shots", NOT_RECORDED),
        # Only recorded while --demo-order existed (it was removed with the
        # non-similarity orderings on 2026-09-01); absent means "similarity",
        # which is the only ordering the selectors produce now.
        "demo_order": getattr(args, "demo_order", None),
        "methodology": SELECTOR_DESCRIPTIONS.get(name, NOT_RECORDED),
        "pool": pool_stats or {},
    }
    params = {}
    if name in {"balanced-knn", "balanced-target-knn"}:
        # Asked of the selector itself rather than recomputed here, so the odd-k
        # rule lives only in BalancedKNNSelector.class_quotas. num_shots is an
        # int for a live run but NOT_RECORDED when backfilling a run that
        # predates --num-shots, hence the isinstance guard: no quota is better
        # than a wrong one, and better still than crashing the card writer.
        quotas = getattr(selector, "class_quotas", None)
        n_shots = getattr(args, "num_shots", None)
        if quotas is not None and isinstance(n_shots, int):
            params["n_pos_shots"], params["n_neg_shots"] = quotas(n_shots)
    elif name in {"knn", "target-knn"}:
        # None/0 means the demo showed its source's whole candidate list, which
        # is what DEMO_GRANULARITY_NOTE already describes -- nothing to record.
        params["demo_max_candidates"] = getattr(args, "demo_max_candidates", None) or None
    elif name == "wide-pool-knn":
        params["balance_pool_size"] = getattr(args, "balance_pool_size", None)
    elif name == "mmr-knn":
        params["mmr_lambda"] = getattr(args, "mmr_lambda", None)
        params["mmr_pool_size"] = getattr(args, "mmr_pool_size", None)
    elif name == "hybrid-knn":
        params["hybrid_text_weight"] = getattr(args, "hybrid_text_weight", None)
        params["hybrid_pool_size"] = getattr(args, "hybrid_pool_size", None)
    block["params"] = {key: value for key, value in params.items() if value is not None}

    selected = list(getattr(selector, "last_selection", None) or [])
    if getattr(args, "demo_order", "similarity") == "reverse-similarity":
        selected = list(reversed(selected))
    if query is not None or selected:
        block["worked_example"] = {
            "query": query or {},
            # Each row's n_candidates is the pool entry's *full* count. Under
            # --demo-max-candidates the prompt shows fewer, so say so rather
            # than let the table overstate what the model saw.
            "n_candidates_shown_per_demo": params.get("demo_max_candidates") or "all",
            "selected_demos": [
                {"position_in_prompt": position, **entry}
                for position, entry in enumerate(selected, start=1)
            ],
        }
    return block


# --------------------------------------------------------------------------
# Card lifecycle
# --------------------------------------------------------------------------

@dataclass
class RunCard:
    path: Path
    data: dict
    prompt: str | None = None
    system_prompt: str | None = None
    started: float = field(default_factory=time.monotonic)
    # The predictions path as the caller gave it. data["predictions"] is stored
    # repo-relative for portability, which only resolves from the repo root.
    predictions_path: Path | None = None


def repo_relative(path) -> str:
    """Paths are stored repo-relative so a card means the same thing in anyone's
    checkout -- an absolute path from one machine is noise in another's."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def card_path_for(predictions_path, card_stem: str | None = None) -> Path:
    return RUNCARDS_DIR / ((card_stem or Path(predictions_path).stem) + ".md")


def referenced_card_paths(predictions_paths, extra_stems=()) -> list[str]:
    """Cards that results_table.md's Card column can actually link to: one per
    prediction file that has a card, plus any extra stems the table cites
    directly (the baseline card).

    Deliberately not "every file in results/runcards/". A card whose run died
    before writing predictions is an orphan the table never renders, so folding
    it into the table fingerprint would report staleness that rebuilding cannot
    clear. Used by both build_results_table.py and verify_results_table.py, so
    they cannot disagree about what counts."""
    paths = [
        str(card_path_for(path))
        for path in predictions_paths
        if card_path_for(path).exists()
    ]
    paths += [
        str(RUNCARDS_DIR / f"{stem}.md")
        for stem in extra_stems
        if (RUNCARDS_DIR / f"{stem}.md").exists()
    ]
    return sorted(set(paths))


def read_card(path) -> dict:
    """Parse the first fenced json block out of a card."""
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"```json\n(.*?)\n```", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"{path} has no machine-readable json block -- is it a run card?")
    return json.loads(match.group(1))


def start_card(
    predictions_path,
    *,
    formulation: str,
    args,
    eval_set: dict,
    model: dict | None = None,
    demonstrations: dict | None = None,
    prompt: str | None = None,
    system_prompt: str | None = None,
    setting: str | None = None,
    extra: dict | None = None,
    card_stem: str | None = None,
    appends_to_predictions: bool = True,
) -> RunCard:
    """Write (or extend) the run card for `predictions_path` and return a handle.

    Called before the first API call so an interrupted run still leaves a card.
    If a card already exists for this output file -- a `--resume` or an
    `--offset` chunk -- its `segments` list is carried over and this invocation
    is appended to it.

    `appends_to_predictions=False` for a script that rewrites its predictions
    file from scratch every time (run_baselines.py opens it with mode "w"): there
    the earlier invocations contributed nothing to what is on disk now, so
    listing them alongside the current one would misdescribe the file.
    """
    predictions_path = Path(predictions_path)
    path = card_path_for(predictions_path, card_stem)
    path.parent.mkdir(parents=True, exist_ok=True)

    segments = []
    if path.exists() and appends_to_predictions:
        try:
            segments = read_card(path).get("segments", [])
        except (ValueError, json.JSONDecodeError):
            segments = []

    builder = SETTING_BUILDERS.get(formulation)
    data = {
        "card_version": CARD_VERSION,
        "provenance": "recorded",
        "formulation": formulation,
        "card_stem": path.stem,
        # The prompt revision this run was built from (src/llm/prompts.py). The
        # verbatim prompt is stored further down; the version string is what
        # lets a reader group cards without diffing prompt text.
        "prompt_version": PROMPT_VERSION,
        "predictions": repo_relative(predictions_path),
        "predictions_sha256": None,
        "setting": setting or (builder(args) if builder else NOT_RECORDED),
        "eval_set": eval_set,
        "model": model if model is not None else model_block(args),
        "demonstrations": demonstrations or no_demos_block(),
        "segments": segments
        + [
            {
                "command": current_command(),
                "started": datetime.now(timezone.utc).isoformat(),
                "finished": None,
                "git": git_provenance(),
                "args": {key: _jsonable(value) for key, value in sorted(vars(args).items())},
            }
        ],
    }
    if extra:
        data.update(extra)

    card = RunCard(
        path=path,
        data=data,
        prompt=prompt,
        system_prompt=system_prompt,
        predictions_path=predictions_path,
    )
    path.write_text(render_card(card.data, prompt=prompt, system_prompt=system_prompt), encoding="utf-8")
    return card


def finalize_card(card: RunCard | None, *, update: dict | None = None, **stats) -> None:
    """Record completion counts on the current segment and hash the predictions
    file. Safe to call from a `finally` after a crash -- whatever counts the run
    reached are what gets written.

    `update` patches top-level card fields, for a script that can only describe
    its own scope once the work is done (run_baselines.py knows which variants
    it actually scored only after its sweep loop)."""
    if card is None:
        return
    segment = card.data["segments"][-1]
    segment["finished"] = datetime.now(timezone.utc).isoformat()
    segment["wall_seconds"] = round(time.monotonic() - card.started, 1)
    segment.update({key: _jsonable(value) for key, value in stats.items()})
    if update:
        card.data.update(update)
    card.data["predictions_sha256"] = sha256_file(
        card.predictions_path or card.data["predictions"]
    )
    card.path.write_text(
        render_card(card.data, prompt=card.prompt, system_prompt=card.system_prompt),
        encoding="utf-8",
    )


def write_reconstructed_card(
    predictions_path,
    *,
    formulation: str,
    setting: str,
    eval_set: dict,
    model: dict,
    demonstrations: dict,
    segment: dict,
    prompt: str | None = None,
    system_prompt: str | None = None,
    card_stem: str | None = None,
    extra: dict | None = None,
) -> Path:
    """Write a card for a run that predates automatic run cards, marked
    `provenance: reconstructed`. Used only by scripts/backfill_runcards.py --
    live runs go through start_card/finalize_card."""
    predictions_path = Path(predictions_path)
    path = card_path_for(predictions_path, card_stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "card_version": CARD_VERSION,
        "provenance": "reconstructed",
        "formulation": formulation,
        "card_stem": path.stem,
        "predictions": repo_relative(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "setting": setting,
        "eval_set": eval_set,
        "model": model,
        "demonstrations": demonstrations,
        "segments": [segment],
    }
    if extra:
        data.update(extra)
    path.write_text(
        render_card(data, prompt=prompt, system_prompt=system_prompt), encoding="utf-8"
    )
    return path


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def _fence(text: str) -> str:
    """A fence at least one backtick longer than the longest run inside `text`,
    so a prompt containing ``` cannot break out of its block."""
    longest = max((len(run) for run in re.findall(r"`+", text or "")), default=0)
    return "`" * max(3, longest + 1)


def _kv_lines(block: dict, skip: tuple[str, ...] = ()) -> list[str]:
    lines = []
    for key, value in block.items():
        if key in skip:
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"- **{key}**: {value}")
    return lines


def _render_demonstrations(block: dict) -> list[str]:
    mode = block.get("mode", "none")
    lines = ["## Demonstrations", ""]

    if mode == "none":
        lines += [block.get("reason", "No demonstrations."), ""]
        return lines

    if mode == "static_inline":
        lines += [
            "Fixed demonstrations, identical in every prompt of this run.",
            "",
            f"- **constant**: `{block.get('constant')}` in `{block.get('defined_in')}`",
            f"- **count**: {block.get('n_demos', NOT_RECORDED)}",
            f"- **origin**: {block.get('origin', NOT_RECORDED)}",
        ]
        if block.get("note"):
            lines.append(f"- **note**: {block['note']}")
        lines.append("")
        return lines

    if mode == "static":
        lines += [
            "Fixed demonstrations, identical in every prompt of this run.",
            "",
            f"- **file**: `{block.get('path')}`",
            f"- **sha256**: `{block.get('sha256')}`",
            f"- **count**: {block.get('n_demos', NOT_RECORDED)}",
        ]
        origin = block.get("origin", {})
        if origin:
            lines.append(
                "- **origin**: mined from the `{split}` split by `{mined_with}`".format(
                    split=origin.get("split", NOT_RECORDED),
                    mined_with=origin.get("mined_with", NOT_RECORDED),
                )
                + (f", window `{origin['window']}`" if origin.get("window") else "")
            )
        if block.get("note"):
            lines.append(f"- **note**: {block['note']}")
        if block.get("error"):
            lines.append(f"- **error**: {block['error']}")
        demos = block.get("demos") or []
        if demos:
            lines += ["", "The examples themselves:", ""]
            keys = [key for key in demos[0].keys()]
            lines.append("| " + " | ".join(keys) + " |")
            lines.append("|" + "---|" * len(keys))
            for demo in demos:
                cells = [
                    json.dumps(demo.get(key), ensure_ascii=False)
                    if isinstance(demo.get(key), (dict, list))
                    else str(demo.get(key))
                    for key in keys
                ]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        return lines

    # dynamic
    demo_order = block.get("demo_order")
    order_note = f", demo order `{demo_order}`" if demo_order else ""
    lines += [
        f"Retrieved per query by the `{block.get('selector')}` selector "
        f"(`--num-shots {block.get('num_shots')}`{order_note}).",
        "",
        "**Selection methodology.** " + str(block.get("methodology", NOT_RECORDED)),
        "",
    ]
    params = block.get("params") or {}
    if params:
        lines += ["**Selector parameters.**", ""] + _kv_lines(params) + [""]
    pool = block.get("pool") or {}
    if pool:
        lines += ["**Demonstration pool.**", ""] + _kv_lines(pool) + [""]
    demo_max_candidates = (block.get("params") or {}).get("demo_max_candidates")
    lines += [
        DEMO_TRUNCATION_NOTE.format(n=demo_max_candidates)
        if demo_max_candidates
        else DEMO_GRANULARITY_NOTE,
        "",
    ]

    example = block.get("worked_example")
    if example:
        query = example.get("query") or {}
        lines += [
            "**Worked example** -- the first query handled by the most recent "
            "invocation of this run, and the demonstrations actually retrieved for it:",
            "",
            "Query: " + ", ".join(f"`{key}`={value}" for key, value in query.items()),
            "",
        ]
        selected = example.get("selected_demos") or []
        if selected:
            keys = [key for key in selected[0].keys()]
            lines.append("| " + " | ".join(keys) + " |")
            lines.append("|" + "---|" * len(keys))
            for entry in selected:
                lines.append("| " + " | ".join(str(entry.get(key)) for key in keys) + " |")
            shown = example.get("n_candidates_shown_per_demo", "all")
            lines += [
                "",
                "Rows are listed in the order they appear in the prompt. "
                f"`n_candidates` is each demo source's full candidate count; "
                f"the prompt showed **{shown}** of them per demo.",
            ]
        else:
            lines.append("_No selection was captured for this run._")
        lines.append("")
    return lines


def render_card(data: dict, *, prompt: str | None = None, system_prompt: str | None = None) -> str:
    stem = data.get("card_stem") or Path(data["predictions"]).stem
    lines = [f"# {stem}", ""]

    if data.get("provenance") == "reconstructed":
        lines += [
            "> **Reconstructed card.** This run predates automatic run cards. Fields "
            "below were recovered from the prediction file and from git history; "
            f'anything the run never recorded is written as "{NOT_RECORDED}".',
            "",
        ]

    lines += ["```json", json.dumps(data, indent=1, ensure_ascii=False, default=str), "```", ""]

    segments = data.get("segments") or []
    last = segments[-1] if segments else {}
    git = last.get("git") or {}
    header = []
    if last.get("started"):
        header.append(f"Run at {last['started']}")
    if git.get("commit"):
        dirty = git.get("dirty")
        suffix = " (dirty tree)" if dirty else "" if dirty is False else ""
        header.append(f"git `{git['commit']}`{suffix}")
    if git.get("prompts_py_blob"):
        header.append(f"prompts.py blob `{git['prompts_py_blob']}`")
    if header:
        lines += [" · ".join(header), ""]

    lines += [
        "## Predictions",
        "",
        f"- **file**: `{data['predictions']}`",
        f"- **sha256**: `{data.get('predictions_sha256')}`",
    ]
    counts = {
        key: value
        for key, value in last.items()
        if key.startswith("n_") or key in {"prompt_tokens", "completion_tokens", "thoughts_tokens", "wall_seconds"}
    }
    if counts:
        lines += _kv_lines(counts)
    if len(segments) > 1:
        lines.append(
            f"- **note**: produced by {len(segments)} invocations (resume / offset chunks); "
            "see `segments` in the json block above for each one."
        )
    lines.append("")

    lines += ["## Setting", "", str(data.get("setting", NOT_RECORDED)), ""]

    eval_set = data.get("eval_set") or {}
    lines += ["## Evaluation set", ""] + _kv_lines(eval_set) + [""]

    lines += ["## Model and inference", ""] + _kv_lines(data.get("model") or {}) + [""]

    lines += _render_demonstrations(data.get("demonstrations") or {"mode": "none"})

    lines += ["## Command", ""]
    for index, segment in enumerate(segments, start=1):
        if len(segments) > 1:
            lines += [f"Invocation {index} ({segment.get('started', NOT_RECORDED)}):", ""]
        lines += ["```", segment.get("command", NOT_RECORDED), "```", ""]

    if system_prompt:
        fence = _fence(system_prompt)
        lines += ["## System prompt", "", fence, system_prompt, fence, ""]

    if prompt:
        fence = _fence(prompt)
        lines += [
            "## Prompt (first call of the most recent invocation, verbatim)",
            "",
            f"{len(prompt)} characters. Demonstrations, if any, are rendered inline below.",
            "",
            fence,
            prompt,
            fence,
            "",
        ]

    return "\n".join(lines)
