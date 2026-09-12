"""Write run cards for LLM runs captured before run cards existed.

Runs launched by a current scripts/run_llm_*.py write their own card (see
src/eval/run_card.py). This script backfills the ones that predate that: it
recovers what it can and writes a card marked `provenance: reconstructed`,
with every field the run genuinely never captured written as "not recorded".

The hard part is the prompt, which the JSONLs never stored -- only
`prompt_chars` (its length) and `prompt_tokens`. It is rebuilt from the
recorded per-run config plus the `src/llm/prompts.py` version in effect at the
time, using `prompt_chars` as an exact oracle: a reconstruction is accepted
only when its length matches the recorded value exactly. Runs whose prompt
cannot be reproduced that way still get a card, minus the prompt section.

This matters because the SFF relation was mistranslated as "sufficient" in the
prompts of every run captured before 2026-08-15 (see the diary entry
`2026-08-15_sff_prompt_correction.tex`); reporting those runs honestly needs
the prompt text as it actually was, not a description of it.

This is a one-off migration tool, not part of the normal loop -- rerunning it
is safe but only ever rewrites reconstructed cards, never recorded ones.

Usage:
    python scripts/backfill_runcards.py               # write all missing cards
    python scripts/backfill_runcards.py --dry-run     # report only, write nothing
    python scripts/backfill_runcards.py --file NAME   # one run, print its prompt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from src.data.loader import load_components  # noqa: E402
from src.embeddings.encoder import encode_components  # noqa: E402
from src.eval.run_card import (  # noqa: E402
    NOT_RECORDED,
    RUNCARDS_DIR,
    SETTING_BUILDERS,
    card_path_for,
    dynamic_demos_block,
    eval_set_block,
    inline_demos_block,
    no_demos_block,
    read_card,
    static_demos_block,
    write_reconstructed_card,
)
from src.features.build_features import chain_prefix  # noqa: E402
from src.retrieval.selectors import (  # noqa: E402
    BalancedKNNSelector,
    HybridKNNSelector,
    KNNSelector,
    MMRKNNSelector,
    build_query_candidate_structure,
)

SELECTOR_STYLES = {
    "knn", "balanced-knn", "balanced-target-knn", "wide-pool-knn", "target-knn",
    "mmr-knn", "hybrid-knn",
}

# Mirrors the same-named sets in scripts/run_llm_candidate_selection.py -- the two
# axes a k-NN selector varies along, kept as sets so a rebuilt selector can't miss
# one of them (an omitted target-context key silently degrades to source-only
# retrieval and would reproduce the wrong demos).
BALANCED_SELECTORS = {"balanced-knn", "balanced-target-knn"}
TARGET_CONTEXT_SELECTORS = {"target-knn", "balanced-target-knn"}


def _is_legacy_wide_pool(record: dict) -> bool:
    """True for a pre-2026-08-15 run that recorded selector="balanced-knn" back
    when that name meant today's `wide-pool-knn` (a widened seeding window)
    rather than an equal positive/negative split. Those runs have no
    `n_pos_shots` field at all -- see PLAN.md, Demonstration Selection
    Strategies, and diary/GUIDELINES.md on checking key presence."""
    return record.get("selector") == "balanced-knn" and "n_pos_shots" not in record


# --------------------------------------------------------------------------
# historical prompts.py versions
# --------------------------------------------------------------------------

def prompts_commits() -> list[str]:
    """Every commit that touched prompts.py, newest first."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--format=%h", "--", "src/llm/prompts.py"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return out


_module_cache: dict[str, object] = {}


def load_prompts_at(commit: str):
    """Import prompts.py as it existed at `commit`."""
    if commit in _module_cache:
        return _module_cache[commit]
    source = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:src/llm/prompts.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    tmp = Path(tempfile.mkdtemp()) / "prompts_historical.py"
    tmp.write_text(source)
    spec = importlib.util.spec_from_file_location(f"prompts_{commit}", tmp)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _module_cache[commit] = module
    return module


# --------------------------------------------------------------------------
# data the prompts were built from
# --------------------------------------------------------------------------

_candidates_cache: dict[tuple[str, str], pd.DataFrame] = {}


def candidates(split: str, window: str) -> pd.DataFrame:
    key = (split, window)
    if key not in _candidates_cache:
        _candidates_cache[key] = pd.read_parquet(
            ROOT / f"data/candidates_{split}_{window}.parquet"
        )
    return _candidates_cache[key]


_selector_cache: dict[tuple, object] = {}


def selector_for(record: dict):
    """Rebuild the demonstration selector this run used."""
    name = "wide-pool-knn" if _is_legacy_wide_pool(record) else record.get("selector")
    window = record["window"]
    key = (name, window, record.get("balance_pool_size"),
           record.get("mmr_lambda"), record.get("mmr_pool_size"),
           record.get("hybrid_text_weight"), record.get("hybrid_pool_size"))
    if key in _selector_cache:
        return _selector_cache[key]

    # A run predating a selector's own flags has no column for them, so the
    # selector cannot be rebuilt at all. Say that, rather than letting a
    # TypeError deep in the selector be swallowed by reconstruct()'s per-commit
    # `except Exception` and misreported as "no prompts.py version matched".
    required = {
        "mmr-knn": ("mmr_lambda", "mmr_pool_size"),
        "hybrid-knn": ("hybrid_text_weight", "hybrid_pool_size"),
        "wide-pool-knn": ("balance_pool_size",),
    }.get(name, ())
    absent = [field for field in required if record.get(field) is None]
    if absent:
        raise LookupError(
            f"{name} selector parameters {absent} are not recorded in this run's "
            "schema, so its demonstrations cannot be reproduced"
        )

    train = candidates("train", window)
    components = load_components("data/raw/components_df.csv")
    # Pinned to the MiniLM cache rather than left to the default, because every
    # run old enough to need backfilling predates --embedding-model and was
    # therefore retrieved with MiniLM vectors -- reproducing it with whatever
    # encoder is default today would put a false retrieval in the card.
    embeddings, index = encode_components(
        components,
        cache_npy="data/embeddings_all.npy",
        cache_index="data/embeddings_index.csv",
    )
    if name in BALANCED_SELECTORS:
        sel = BalancedKNNSelector(train, embeddings, index,
                                  use_target_context=(name in TARGET_CONTEXT_SELECTORS))
    elif name == "mmr-knn":
        sel = MMRKNNSelector(train, embeddings, index,
                             mmr_lambda=record.get("mmr_lambda"),
                             pool_size=record.get("mmr_pool_size"))
    elif name == "hybrid-knn":
        sel = HybridKNNSelector(train, embeddings, index,
                                text_weight=record.get("hybrid_text_weight"),
                                pool_size=record.get("hybrid_pool_size"))
    else:
        sel = KNNSelector(
            train, embeddings, index,
            pool_size=record.get("balance_pool_size") if name == "wide-pool-knn" else None,
            use_target_context=(name in TARGET_CONTEXT_SELECTORS),
        )
    _selector_cache[key] = sel
    return sel


# --------------------------------------------------------------------------
# prompt construction, per formulation
# --------------------------------------------------------------------------

def build_prompt(record: dict, P) -> tuple[str, str]:
    """Rebuild one prompt with prompts.py module `P`. Returns (prompt, how)."""
    formulation = record["formulation"]

    if formulation == "f1_pairwise":
        cands = candidates(record["split"], record["window"])
        match = cands[(cands.doc_id == record["doc_id"])
                      & (cands.src_id == record["src_id"])
                      & (cands.tgt_id == record["tgt_id"])]
        if match.empty:
            raise LookupError("pair absent from current candidate parquet")
        row = next(match.itertuples(index=False))
        if record["variant"].startswith("zero_shot"):
            return P.build_pairwise_binary_zero_shot_prompt(row), "f1 zero-shot"
        demos = P.load_demonstrations("data/fewshot_demos.json")
        return P.build_pairwise_binary_few_shot_prompt(row, demos), "f1 few-shot"

    if formulation == "f2_source_candidates":
        cands = candidates(record["split"], record["window"])
        group = cands[(cands.doc_id == record["doc_id"])
                      & (cands.src_id == record["src_id"])]
        if group.empty:
            raise LookupError("source group absent from current candidate parquet")
        rows = list(group.itertuples(index=False))
        source_row = rows[0]
        style, name = record.get("prompt_style"), record.get("selector")

        if style == "compact-few-shot":
            return P.build_candidate_selection_compact_few_shot_prompt(source_row, rows), "f2 compact"
        if style == "few-shot" and name in SELECTOR_STYLES:
            sel = selector_for(record)
            query = {"doc_id": source_row.doc_id, "src_id": source_row.src_id}
            if name in TARGET_CONTEXT_SELECTORS:
                query["candidate_tgt_ids"] = [r.tgt_id for r in rows]
            if name == "hybrid-knn":
                query["structure"] = build_query_candidate_structure(source_row, rows)
            demos = sel.select(query, record.get("num_shots"))
            if record.get("demo_order") == "reverse-similarity":
                demos = list(reversed(demos))
            return (P.build_candidate_selection_dynamic_few_shot_prompt(source_row, rows, demos),
                    f"f2 few-shot {name}")
        if style == "few-shot":
            return P.build_candidate_selection_few_shot_prompt(source_row, rows), "f2 few-shot static"
        return P.build_candidate_selection_zero_shot_prompt(source_row, rows), "f2 zero-shot"

    if formulation == "f3_chain_reconstruction":
        components = load_components("data/raw/components_df.csv")
        components = components.assign(chain_prefix=components["comp_id"].map(chain_prefix))
        chain = components[(components.doc_id == record["doc_id"])
                           & (components.chain_prefix == record["chain_prefix"])]
        if chain.empty:
            raise LookupError("chain absent from components")
        chain_rows = list(chain.itertuples(index=False))
        if record["variant"].startswith("zero_shot"):
            return P.build_chain_reconstruction_zero_shot_prompt(chain_rows), "f3 zero-shot"
        demos = P.load_chain_demonstrations("data/fewshot_chain_demos.json")
        return P.build_chain_reconstruction_few_shot_prompt(chain_rows, demos), "f3 few-shot"

    raise NotImplementedError(formulation)


SYSTEM_PROMPT_ATTR = {
    "f1_pairwise": "PAIRWISE_BINARY_SYSTEM",
    "f2_source_candidates": "CANDIDATE_SELECTION_SYSTEM",
    "f3_chain_reconstruction": "CHAIN_RECONSTRUCTION_SYSTEM",
}

DEMOS_PATH = {
    "f1_pairwise": "data/fewshot_demos.json",
    "f3_chain_reconstruction": "data/fewshot_chain_demos.json",
}


def _setting_shim(record: dict):
    """A stand-in for the argparse Namespace the setting templates expect,
    populated from the prediction record's own config columns."""
    return SimpleNamespace(
        threshold=record.get("threshold", NOT_RECORDED),
        top1_per_source=bool(record.get("top1_per_source")),
        max_chain_size=record.get("max_chain_size"),
    )


def _model_block(record: dict) -> dict:
    """Model settings as recorded. `temperature` follows the presence-vs-null
    rule from src/eval/run_fingerprint.py: a run whose schema has no temperature
    column predates the --temperature flag, when the client hardcoded 0."""
    block = {
        "model": record.get("model", NOT_RECORDED),
        "provider": record.get("provider", NOT_RECORDED),
        "max_tokens": NOT_RECORDED,
        "thinking_budget": NOT_RECORDED,
        "thinking_level": NOT_RECORDED,
        "api_key_env_vars": NOT_RECORDED,
    }
    if "temperature" in record:
        block["temperature"] = record["temperature"]
        if record["temperature"] is None:
            block["temperature_note"] = "field present but null -- not passed, provider default"
    else:
        block["temperature"] = 0
        block["temperature_note"] = (
            "no temperature column in this run's schema, so it predates the "
            "--temperature flag, when the client hardcoded temperature=0"
        )
    return block


def _eval_set(path: Path, record: dict) -> dict:
    """Scope of the run, measured from the prediction file itself rather than
    the candidate parquet -- these runs were often partial (--limit*)."""
    frame = pd.read_json(path, lines=True)
    pairs = frame.drop_duplicates(["doc_id", "src_id", "tgt_id"])
    formulation = record["formulation"]
    if formulation == "f3_chain_reconstruction":
        unit_name, n_units = "chains (one LLM call each)", len(
            pairs.drop_duplicates(["doc_id", "chain_prefix"])
        )
    elif formulation == "f2_source_candidates":
        unit_name, n_units = "source groups (one LLM call each)", len(
            pairs.drop_duplicates(["doc_id", "src_id"])
        )
    else:
        unit_name, n_units = "candidate pairs (one LLM call each)", len(pairs)
    return eval_set_block(
        split=record.get("split", NOT_RECORDED),
        window=record.get("window", NOT_RECORDED),
        n_documents=int(pairs["doc_id"].nunique()),
        n_units=int(n_units),
        unit_name=unit_name,
        n_pairs=int(len(pairs)),
        n_positive=int((pairs["label"] == 1).sum()) if "label" in pairs else None,
        extra={
            "measured_from": "the prediction file, not the candidate parquet -- these "
            "runs were often partial (--limit / --offset), and the flags that scoped "
            f"them are {NOT_RECORDED}",
        },
    )


def _demonstrations(record: dict, selection: list[dict] | None, prompt_recovered: bool) -> dict:
    formulation = record["formulation"]
    variant = str(record.get("variant", ""))

    if formulation in {"f1_pairwise", "f3_chain_reconstruction"}:
        if variant.startswith("zero_shot"):
            return no_demos_block()
        return static_demos_block(
            DEMOS_PATH[formulation],
            note=(
                "the demos file is read as it stands today; the run's own --demos-path "
                f"is {NOT_RECORDED}, but the reconstructed prompt built from this file "
                "matches the recorded prompt_chars exactly, so its contents were the "
                "same when the run happened"
                if prompt_recovered
                else f"the run's own --demos-path is {NOT_RECORDED} and its prompt could "
                "not be reproduced, so it is not certain this file is unchanged since"
            ),
        )

    style = record.get("prompt_style")
    name = "wide-pool-knn" if _is_legacy_wide_pool(record) else record.get("selector")
    if style == "compact-few-shot":
        return inline_demos_block("CANDIDATE_SELECTION_COMPACT_FEW_SHOT_EXAMPLES")
    if style == "few-shot" and name in SELECTOR_STYLES:
        block = dynamic_demos_block(
            SimpleNamespace(
                selector=name,
                num_shots=record.get("num_shots", NOT_RECORDED),
                demo_order=record.get("demo_order", "similarity"),
                balance_pool_size=record.get("balance_pool_size"),
                mmr_lambda=record.get("mmr_lambda"),
                mmr_pool_size=record.get("mmr_pool_size"),
                hybrid_text_weight=record.get("hybrid_text_weight"),
                hybrid_pool_size=record.get("hybrid_pool_size"),
            ),
            SimpleNamespace(
                last_selection=selection or [],
                class_quotas=BalancedKNNSelector.class_quotas,
            ),
            query={
                "doc_id": record["doc_id"],
                "src_id": record.get("src_id"),
            },
            pool_stats={
                "source_split": "train",
                "retrieval_key": (
                    "source embedding + mean-pooled candidate-target embeddings"
                    if name in TARGET_CONTEXT_SELECTORS
                    else "source embedding"
                ),
            },
        )
        if selection is None:
            block["worked_example"] = {
                "note": "could not be recovered -- this run's prompt was not reproducible"
            }
        return block
    if style == "few-shot":
        return inline_demos_block("CANDIDATE_SELECTION_FEW_SHOT_EXAMPLES")
    return no_demos_block()


def write_card(path: Path, record: dict, prompt: str | None, commit: str | None,
               how: str, note: str, selection: list[dict] | None) -> Path:
    formulation = record["formulation"]
    module = load_prompts_at(commit) if commit else None
    system_prompt = (
        getattr(module, SYSTEM_PROMPT_ATTR.get(formulation, ""), None) if module else None
    )
    builder = SETTING_BUILDERS.get(formulation)
    setting = builder(_setting_shim(record)) if builder else NOT_RECORDED
    if prompt is None:
        setting += (
            "\n\nThe exact prompt for this run could not be reproduced from "
            f"src/llm/prompts.py history ({note}), so no prompt is shown below."
        )
    return write_reconstructed_card(
        path,
        formulation=formulation,
        setting=setting,
        eval_set=_eval_set(path, record),
        model=_model_block(record),
        demonstrations=_demonstrations(record, selection, prompt is not None),
        prompt=prompt,
        system_prompt=system_prompt,
        segment={
            "command": NOT_RECORDED,
            "started": record.get("timestamp", NOT_RECORDED),
            "finished": None,
            "git": {
                "commit": NOT_RECORDED,
                "dirty": None,
                "prompts_py_blob": (
                    f"reproduced by prompts.py @{commit}" if commit else NOT_RECORDED
                ),
            },
            "args": NOT_RECORDED,
        },
        extra={
            "reconstruction": {
                "prompt_recovered": prompt is not None,
                "prompts_py_commit": commit or NOT_RECORDED,
                "builder": how if prompt is not None else NOT_RECORDED,
                "verified_by": (
                    f"rebuilt prompt length == recorded prompt_chars ({record['prompt_chars']})"
                    if prompt is not None
                    else note
                ),
            }
        },
    )


def first_usable_record(path: Path) -> dict | None:
    with open(path) as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("prompt_chars"):
                return record
    return None


def reconstruct(record: dict, commits: list[str]) -> tuple[str | None, str | None, str, str]:
    """Search prompts.py versions for one reproducing prompt_chars exactly.
    Returns (prompt, commit, how, note)."""
    want = record["prompt_chars"]
    last_note = "no prompts.py version reproduced prompt_chars"
    for commit in commits:
        try:
            prompt, how = build_prompt(record, load_prompts_at(commit))
        except (LookupError, NotImplementedError) as exc:
            return None, None, "", str(exc)
        except Exception as exc:  # builder absent at this commit, etc.
            last_note = (
                "no prompts.py version reproduced prompt_chars "
                f"(last error, from the oldest version tried: {type(exc).__name__}: {exc})"
            )
            continue
        if len(prompt) == want:
            return prompt, commit, how, "verified against prompt_chars"
    return None, None, "", last_note


def selection_for(record: dict) -> list[dict] | None:
    """The demonstrations the just-rebuilt prompt actually used. selector_for
    caches its selectors, so this reads back the same instance build_prompt
    called select() on."""
    if record.get("prompt_style") != "few-shot" or record.get("selector") not in SELECTOR_STYLES:
        return None
    return list(getattr(selector_for(record), "last_selection", []) or [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results/llm")
    parser.add_argument("--file", default=None,
                        help="Reconstruct one run by filename and print its prompt.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be written without writing any card.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rewrite reconstructed cards that already exist. Cards from "
                             "a real run (provenance: recorded) are never overwritten.")
    args = parser.parse_args()

    commits = prompts_commits()
    results_dir = ROOT / args.results_dir
    paths = ([results_dir / args.file] if args.file
             else sorted(results_dir.glob("*.jsonl")))

    written = 0
    recovered = 0
    rows = []
    for path in paths:
        record = first_usable_record(path)
        if record is None:
            rows.append((path.name, None, None, "no usable record -- no card written"))
            continue

        card = card_path_for(path)
        if card.exists() and not args.file:
            existing = read_card(card).get("provenance")
            if existing == "recorded":
                rows.append((path.name, record["prompt_chars"], None,
                             "skipped -- card was written by the run itself"))
                continue
            if not args.overwrite:
                rows.append((path.name, record["prompt_chars"], None,
                             "skipped -- reconstructed card already exists (--overwrite to redo)"))
                continue

        prompt, commit, how, note = reconstruct(record, commits)
        if prompt is not None:
            recovered += 1
        rows.append((path.name, record["prompt_chars"], commit, note))

        if args.file:
            print(f"# {path.name}")
            print(f"# reconstructed from prompts.py @{commit} ({how}); {note}")
            print(f"# doc_id={record['doc_id']} src_id={record.get('src_id')}")
            print("# " + "-" * 70)
            print(prompt if prompt is not None else "(prompt not reproducible)")
            continue

        if not args.dry_run:
            # Only report a retrieval when the prompt it produced was verified.
            # The selector is left populated by the last (failed) attempt
            # otherwise, and presenting that as the run's demonstrations would
            # be a fabrication.
            selection = selection_for(record) if prompt is not None else None
            write_card(path, record, prompt, commit, how, note, selection)
            written += 1

    if args.file:
        return

    print(
        f"=== {recovered}/{len(rows)} prompts reproduced and verified against prompt_chars; "
        f"{written} card(s) {'would be ' if args.dry_run else ''}written to {RUNCARDS_DIR} ===\n"
    )
    for name, want, commit, note in rows:
        status = f"OK  @{commit}" if commit else "--         "
        print(f"{status} {str(want):>6}  {name[:56]:56} {note}")
    print(
        "\nCards without a reproduced prompt still record the setting, evaluation set, "
        "model and demonstrations; their prompt section is omitted rather than guessed."
    )


if __name__ == "__main__":
    main()
