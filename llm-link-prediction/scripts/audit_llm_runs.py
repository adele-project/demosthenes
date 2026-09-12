"""Audit results/llm/*.jsonl for duplicate configs, unfinished runs, and known
schema-drift bugs. Read-only: never modifies, deletes, or moves anything under
results/llm/ -- it only produces a report for a human to act on (per the
diary's "Open issues" list: results/llm/ "may [have] outright duplicate or
half-finished runs sitting in there").

Companion to scripts/build_results_table.py's own always-on (lighter) "Duplicate
configs detected" section: that one only compares recorded config fields; this
one additionally checks row counts against the candidate universe (catching
unfinished/aborted runs a config-only comparison can't see) and known field
bugs. Meant for a periodic/one-off review, not a per-commit gate.

    python scripts/audit_llm_runs.py
    python scripts/audit_llm_runs.py --min-fraction 0.3 --output /tmp/report.md
"""
from __future__ import annotations

import argparse
import collections
import glob
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.eval.metrics import load_predictions
from src.eval.run_fingerprint import extract_llm_config, fingerprint_key

RESULTS_DIR = Path("results")
LLM_DIR = RESULTS_DIR / "llm"

# Filenames matching this are usually deliberate small/partial runs (prompt
# shopping, a quick sanity check), not bugs -- but the heuristic is unreliable
# both ways (see the docstring on _is_suppressed), so matches are listed
# separately for manual review rather than dropped silently.
_SUPPRESS_PATTERN = re.compile(r"sample|balanced|proxy|limit", re.IGNORECASE)


def _expected_count(split, window, cache: dict) -> int | None:
    key = (split, window)
    if key not in cache:
        path = Path(f"data/candidates_{split}_{window}.parquet")
        cache[key] = int(len(pd.read_parquet(path))) if path.exists() else None
    return cache[key]


def _is_suppressed(path: str) -> bool:
    """True if the filename hints at a deliberate small/partial run. Unreliable
    both directions: `..._full_limit0.jsonl` contains "limit" yet is a complete
    2,898-row run, while `..._full.jsonl` (no matching substring) is genuinely
    an abandoned 168-row run -- so suppressed files are still reported, just in
    their own section, not silently dropped."""
    return bool(_SUPPRESS_PATTERN.search(Path(path).name))


def _audit_file(path: str, candidate_cache: dict) -> dict:
    raw = load_predictions(path)
    config = extract_llm_config(raw)
    n_unique_keys = int(raw.drop_duplicates(["doc_id", "src_id", "tgt_id"]).shape[0])
    n_error_rows = int(raw["error"].notna().sum()) if "error" in raw.columns else 0
    expected = _expected_count(config.get("split"), config.get("window"), candidate_cache)
    return {
        "path": path,
        "config": config,
        "fingerprint": fingerprint_key(config),
        "n_total_raw": len(raw),
        "n_unique_keys": n_unique_keys,
        "n_error_rows": n_error_rows,
        "expected_count": expected,
        "completion_fraction": (n_unique_keys / expected) if expected else None,
    }


def _rel(path: str) -> str:
    return str(Path(path).relative_to(RESULTS_DIR))


def _render_report(entries: list[dict], min_fraction: float) -> str:
    by_fingerprint = collections.defaultdict(list)
    for entry in entries:
        by_fingerprint[entry["fingerprint"]].append(entry)
    duplicate_groups = [group for group in by_fingerprint.values() if len(group) > 1]

    low_completion, suppressed = [], []
    for entry in entries:
        fraction = entry["completion_fraction"]
        if fraction is None or fraction >= min_fraction:
            continue
        (suppressed if _is_suppressed(entry["path"]) else low_completion).append(entry)

    schema_drift = [
        entry for entry in entries
        if entry["config"].get("prompt_style") == "few-shot"
        and "zero_shot" in str(entry["config"].get("variant"))
    ]

    excess_rows = [
        entry for entry in entries
        if entry["expected_count"] and entry["n_total_raw"] > entry["expected_count"]
    ]

    lines = [
        "# results/llm/ audit report\n",
        "Read-only sweep by `scripts/audit_llm_runs.py` -- flags candidates for human "
        "review, never modifies files. Pass --output to also save a copy.\n",
    ]

    lines.append(f"\n## Duplicate-config groups ({len(duplicate_groups)})\n")
    lines.append(
        "Files matching on formulation/variant/window/split/model/prompt_style and on "
        "value + presence of every config field. Some groups are a real bug (an aborted "
        "run and its silent rerun); others are intentional variation the schema doesn't "
        "capture (a deliberately smaller sample). Row counts below (and the "
        "low-completion section) are what distinguish the two -- this list alone can't.\n"
    )
    if duplicate_groups:
        for group in duplicate_groups:
            names = ", ".join(
                f"`{_rel(e['path'])}` ({e['n_unique_keys']} unique rows)" for e in group
            )
            lines.append(
                f"- {group[0]['config'].get('formulation')} / {group[0]['config'].get('model')}: {names}"
            )
    else:
        lines.append("_None._")

    lines.append(f"\n## Low-completion flags ({len(low_completion)})\n")
    lines.append(
        f"Unique-row-count / expected-candidate-count below {min_fraction:.0%} -- likely "
        "an unfinished or abandoned run.\n"
    )
    if low_completion:
        for e in low_completion:
            lines.append(
                f"- `{_rel(e['path'])}`: {e['n_unique_keys']}/{e['expected_count']} "
                f"unique rows ({e['completion_fraction']:.1%}), {e['n_error_rows']} error rows"
            )
    else:
        lines.append("_None._")

    lines.append(f"\n## Suppressed by filename heuristic — verify manually ({len(suppressed)})\n")
    lines.append(
        "Filename contains sample/balanced/proxy/limit, so the low-completion flag above "
        "was suppressed -- but verify by hand, this heuristic is not reliable (see "
        "docstring on `_is_suppressed`).\n"
    )
    if suppressed:
        for e in suppressed:
            lines.append(
                f"- `{_rel(e['path'])}`: {e['n_unique_keys']}/{e['expected_count']} "
                f"unique rows ({e['completion_fraction']:.1%})"
            )
    else:
        lines.append("_None._")

    lines.append(f"\n## Schema-drift flags ({len(schema_drift)})\n")
    lines.append(
        "`prompt_style` is few-shot but `variant` still says zero_shot -- a stale field "
        "from an older script version, not a config that should be trusted at face value.\n"
    )
    if schema_drift:
        for e in schema_drift:
            lines.append(f"- `{_rel(e['path'])}`: variant={e['config'].get('variant')!r}")
    else:
        lines.append("_None._")

    lines.append(f"\n## Excess-row flags ({len(excess_rows)})\n")
    lines.append(
        "More raw rows than the candidate universe allows -- consistent with stale "
        "`--resume`-appended error rows that were never purged from the file.\n"
    )
    if excess_rows:
        for e in excess_rows:
            lines.append(
                f"- `{_rel(e['path'])}`: {e['n_total_raw']} raw rows vs. "
                f"{e['expected_count']} expected candidates"
            )
    else:
        lines.append("_None._")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--min-fraction", type=float, default=0.5,
        help="Flag files whose unique-row-count / expected-candidate-count falls below "
             "this fraction as possibly unfinished (default 0.5).",
    )
    parser.add_argument("--output", default=None, help="Optional path to also write the report to.")
    args = parser.parse_args()

    paths = sorted(glob.glob(str(LLM_DIR / "*.jsonl")))
    candidate_cache: dict = {}
    entries = [_audit_file(path, candidate_cache) for path in paths]

    report = _render_report(entries, args.min_fraction)
    print(report)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
