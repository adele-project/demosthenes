"""Transitive closure over the gold link graph.

If A links to B and B links to C, then A -> C is a *transitive* consequence of
the annotation even though it is not annotated. The corpus prompts instruct the
model to emit only direct links (see src/llm/prompts.py), so closure pairs are
not gold by construction -- they are used to ask how much of a run's error is
transitive rather than arbitrary.
"""
from __future__ import annotations

import pandas as pd

SUP_ONLY = ("SUP",)


def transitive_closure(
    edges: pd.DataFrame,
    doc_ids: list[str] | None = None,
    link_types: tuple[str, ...] | None = SUP_ONLY,
) -> pd.DataFrame:
    """Pairs implied by composing gold edges, excluding the gold edges themselves.

    Composition is iterated to a fixed point within each document. Self-loops
    are dropped (candidate construction cannot express them, see
    src/data/pairs.py), as are pairs that are already annotated.

    link_types=None composes edges of any type; the default composes SUP with
    SUP only, since "A attacks B, B supports C" implies no A-C link.

    Returns doc_id, src_id, tgt_id, link_type. Closure rows are tagged with a
    distinct type ("SUP_trans" for the default rule, "TRANS" for the
    type-agnostic rule) so that they survive the link_type merge in
    src/eval/metrics.py without being pooled into the annotated SUP class.
    """
    frame = edges
    if doc_ids is not None:
        frame = frame[frame["doc_id"].isin(doc_ids)]
    if link_types is not None:
        frame = frame[frame["link_type"].isin(link_types)]
        composed_type = f"{link_types[0]}_trans" if len(link_types) == 1 else "TRANS"
    else:
        composed_type = "TRANS"

    rows: list[tuple[str, str, str, str]] = []
    for doc_id, group in frame.groupby("doc_id"):
        gold = set(zip(group["src_id"], group["tgt_id"]))
        reach = set(gold)
        while True:
            new = {
                (a, c)
                for (a, b) in reach
                for (b2, c) in reach
                if b == b2 and a != c and (a, c) not in reach
            }
            if not new:
                break
            reach |= new
        for src_id, tgt_id in sorted(reach - gold):
            rows.append((doc_id, src_id, tgt_id, composed_type))

    return pd.DataFrame(rows, columns=["doc_id", "src_id", "tgt_id", "link_type"])


def closure_types_arg(value: str) -> tuple[str, ...] | None:
    """Parse --closure-types: "SUP" (default rule) or "all" (type-agnostic)."""
    if value.strip().lower() == "all":
        return None
    return tuple(part.strip().upper() for part in value.split(",") if part.strip())
