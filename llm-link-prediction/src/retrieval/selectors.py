from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


# Placeholder confidences a demo answers with: gold labels are binary, so these
# only teach the JSON answer shape (see _build_candidate_demo).
LINKED_CONFIDENCE = 0.9
UNLINKED_CONFIDENCE = 0.1


class DemonstrationSelector(ABC):
    @abstractmethod
    def select(self, query: dict, k: int) -> list[dict]:
        """Return k training demonstration records for the given query."""


def _build_candidate_demo(group: pd.DataFrame) -> dict:
    """Build one source-with-candidates demo dict from a (doc_id, src_id) group
    of train_candidates rows, in the shape prompts._format_candidate_demo expects.

    Confidence values are fixed placeholders (0.9 linked / 0.1 unlinked) -- gold
    labels are binary, so this only teaches the JSON answer shape, matching the
    convention already used for F1's dynamic few-shot demos.

    `confidence_by_target` is keyed by the candidate's 1-based position in this
    list, not by tgt_id: since v2 the prompt shows targets only as numbers, so a
    demo answering with dataset ids would teach the wrong answer format. `tgt_id`
    is still carried for provenance but is never rendered.
    """
    first = group.iloc[0]
    candidates = [
        {
            "tgt_id": row.tgt_id,
            "tgt_tag_type": row.tgt_tag_type,
            "tgt_T": None if pd.isna(row.tgt_T) else row.tgt_T,
            "tgt_text": row.tgt_text,
            # Carried for truncate_candidate_demo only; never rendered, same as tgt_id.
            "positional_gap": int(row.positional_gap),
        }
        for row in group.itertuples(index=False)
    ]
    confidence_by_target = {
        str(index): LINKED_CONFIDENCE if int(row.label) == 1 else UNLINKED_CONFIDENCE
        for index, row in enumerate(group.itertuples(index=False), start=1)
    }
    return {
        "doc_id": first.doc_id,
        "src_id": first.src_id,
        "src_tag_type": first.src_tag_type,
        "src_T": None if pd.isna(first.src_T) else first.src_T,
        "src_text": first.src_text,
        "candidates": candidates,
        "confidence_by_target": confidence_by_target,
    }


def truncate_candidate_demo(demo: dict, max_candidates: int) -> dict:
    """Show only `max_candidates` of a demo's candidate targets.

    A wchain demo carries its source's whole candidate list (mean ~25 targets,
    max 77), which is what pushes a 2-shot F2 prompt past Gemma's 16k
    input-token quota. Truncating keeps dynamic retrieval at a static-sized
    prompt, and separates "which source the demo comes from" from "how many
    candidates it shows" -- the two axes static and target-knn vary together.

    Linked candidates are always kept; the remaining slots go to the unlinked
    candidates nearest the source in document position, i.e. the hard negatives
    (a target three paragraphs away is the one confused with a link; one thirty
    away is not). The kept set is then re-sorted by positional_gap so the demo
    reads in document order exactly as an untruncated one does.

    This is a rendering step applied to the selector's output, deliberately not
    to its pool: target-knn's retrieval key stays the mean-pool of the source's
    *full* target list, so this flag varies one thing against the existing runs.
    """
    if max_candidates <= 0:
        return demo
    candidates = demo["candidates"]
    if len(candidates) <= max_candidates:
        return demo

    confidence = demo["confidence_by_target"]
    linked = [
        position
        for position in range(len(candidates))
        if confidence[str(position + 1)] == LINKED_CONFIDENCE
    ]
    keep = set(linked[:max_candidates])
    # abs(gap) first (nearest), then the signed gap, then original order -- a
    # total order, so the same demo always truncates the same way.
    filler = sorted(
        (position for position in range(len(candidates)) if position not in keep),
        key=lambda position: (
            abs(candidates[position]["positional_gap"]),
            candidates[position]["positional_gap"],
            position,
        ),
    )
    for position in filler:
        if len(keep) >= max_candidates:
            break
        keep.add(position)

    kept = sorted(keep, key=lambda position: candidates[position]["positional_gap"])
    return {
        **demo,
        "candidates": [candidates[position] for position in kept],
        # Re-keyed to the new 1..m positions: _format_candidate_demo renders
        # targets as their position in the list, so carrying the old map over
        # would teach answers against numbering the prompt never shows.
        "confidence_by_target": {
            str(new_position): confidence[str(position + 1)]
            for new_position, position in enumerate(kept, start=1)
        },
    }


def _clean_value(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _candidate_structure(group: pd.DataFrame) -> dict:
    first = group.iloc[0]
    gaps = group["positional_gap"].astype(float)
    target_types = {
        _clean_value(value)
        for value in group["tgt_tag_type"].tolist()
        if _clean_value(value) is not None
    }
    return {
        "src_tag_type": _clean_value(first.src_tag_type),
        "src_T": _clean_value(first.src_T),
        "n_candidates": int(len(group)),
        "target_types": target_types,
        "mean_abs_gap": float(gaps.abs().mean()) if len(gaps) else 0.0,
        "max_abs_gap": float(gaps.abs().max()) if len(gaps) else 0.0,
        "forward_fraction": float((gaps > 0).mean()) if len(gaps) else 0.0,
    }


def _candidate_structure_from_query(source_row, candidate_rows) -> dict:
    frame = pd.DataFrame([row._asdict() for row in candidate_rows])
    first = source_row
    gaps = frame["positional_gap"].astype(float)
    target_types = {
        _clean_value(value)
        for value in frame["tgt_tag_type"].tolist()
        if _clean_value(value) is not None
    }
    return {
        "src_tag_type": _clean_value(first.src_tag_type),
        "src_T": _clean_value(first.src_T),
        "n_candidates": int(len(frame)),
        "target_types": target_types,
        "mean_abs_gap": float(gaps.abs().mean()) if len(gaps) else 0.0,
        "max_abs_gap": float(gaps.abs().max()) if len(gaps) else 0.0,
        "forward_fraction": float((gaps > 0).mean()) if len(gaps) else 0.0,
    }


def _bounded_numeric_similarity(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1.0)
    return max(0.0, 1.0 - abs(a - b) / scale)


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _structural_similarity(query: dict, candidate: dict) -> float:
    pieces = [
        1.0 if query["src_tag_type"] == candidate["src_tag_type"] else 0.0,
        1.0 if query["src_T"] == candidate["src_T"] else 0.0,
        _bounded_numeric_similarity(query["n_candidates"], candidate["n_candidates"]),
        _jaccard(query["target_types"], candidate["target_types"]),
        _bounded_numeric_similarity(query["mean_abs_gap"], candidate["mean_abs_gap"]),
        _bounded_numeric_similarity(query["max_abs_gap"], candidate["max_abs_gap"]),
        _bounded_numeric_similarity(query["forward_fraction"], candidate["forward_fraction"]),
    ]
    return float(np.mean(pieces))


class KNNSelector(DemonstrationSelector):
    """Retrieves the nearest training source-with-candidates demos by cosine
    similarity of the SOURCE component's embedding, optionally blended with a
    target-context key derived from the query's own candidate targets (see
    use_target_context below).
    """

    def __init__(
        self,
        train_candidates: pd.DataFrame,
        embeddings: np.ndarray,
        index: pd.DataFrame,
        ensure_balance: bool = True,
        pool_size: int | None = None,
        use_target_context: bool = False,
    ) -> None:
        self.ensure_balance = ensure_balance
        self.pool_size = pool_size
        self.use_target_context = use_target_context
        # Most recent select() result, in prompt order -- see _record_selection.
        self.last_selection: list[dict] = []
        comp_row_idx = {
            (doc_id, comp_id): row_idx
            for doc_id, comp_id, row_idx in zip(index.doc_id, index.comp_id, index.row_idx)
        }
        self._comp_row_idx = comp_row_idx
        self._embeddings = embeddings

        pool: list[dict] = []
        pool_row_indices: list[int] = []
        pool_target_ctx: list[np.ndarray] = []
        for (doc_id, src_id), group in train_candidates.groupby(["doc_id", "src_id"], sort=False):
            group = group.sort_values("positional_gap")
            row_idx = comp_row_idx.get((doc_id, src_id))
            if row_idx is None:
                continue
            pool.append(
                {
                    "has_positive": bool((group["label"] == 1).any()),
                    "demo": _build_candidate_demo(group),
                    "structure": _candidate_structure(group),
                    # Identity + shape of this demo, for run-card reporting. A demo
                    # contributes *all* n_candidates of its source to the prompt, so
                    # n_candidates is what a "shot" actually costs in prompt terms.
                    "meta": {
                        "doc_id": doc_id,
                        "src_id": src_id,
                        "n_candidates": int(len(group)),
                        "n_linked": int((group["label"] == 1).sum()),
                    },
                }
            )
            pool_row_indices.append(row_idx)
            if use_target_context:
                pool_target_ctx.append(
                    self._target_context_vec([(doc_id, tgt_id) for tgt_id in group["tgt_id"]])
                )

        if not pool:
            raise ValueError("train_candidates produced an empty demonstration pool.")

        self._pool = pool
        pool_embeddings = embeddings[np.array(pool_row_indices)]
        src_unit = pool_embeddings / np.linalg.norm(pool_embeddings, axis=1, keepdims=True)
        if use_target_context:
            self._pool_unit = self._concat_and_renormalize(src_unit, np.stack(pool_target_ctx))
        else:
            self._pool_unit = src_unit

    def _record_selection(self, chosen: list, scores: np.ndarray, score_name: str) -> None:
        """Stash which demos were picked and how similar they were, so
        scripts/run_llm_*.py can report the actual retrieval in the run card.
        Purely observational -- `select()`'s return value is unaffected.

        The order here is *selection* order, matching what `select()` returns.
        It is not necessarily prompt order: `--demo-order reverse-similarity`
        reverses the demos in the caller, and src/eval/run_card.py applies the
        same flip when it assigns each demo a position in the prompt. A consumer
        that reversed this list itself would double-flip those runs."""
        self.last_selection = [
            {
                "rank": rank,
                score_name: round(float(scores[i]), 4),
                **self._pool[i]["meta"],
            }
            for rank, i in enumerate(chosen, start=1)
        ]

    def _target_context_vec(self, doc_tgt_pairs: list[tuple]) -> np.ndarray:
        """Mean-pool embeddings of a source's candidate targets (all candidates,
        not just linked ones -- the full set is already visible to the LLM in the
        prompt regardless of demo selection, so this isn't a label leak). Falls
        back to an all-zero vector if none resolve, which _concat_and_renormalize
        treats as "no target signal" rather than dividing by zero.
        """
        rows = [self._comp_row_idx[key] for key in doc_tgt_pairs if key in self._comp_row_idx]
        if not rows:
            return np.zeros(self._embeddings.shape[1], dtype=self._embeddings.dtype)
        return self._embeddings[rows].mean(axis=0)

    @staticmethod
    def _concat_and_renormalize(src_unit: np.ndarray, tgt_ctx: np.ndarray) -> np.ndarray:
        """L2-normalize target-context vectors, concatenate with the already-unit
        source vectors, then L2-normalize the concatenation. Equivalent to an
        unweighted average of the source and target-context cosine similarities,
        with no new tunable weight.
        """
        tgt_norm = np.linalg.norm(tgt_ctx, axis=1, keepdims=True)
        tgt_unit = np.divide(tgt_ctx, tgt_norm, out=np.zeros_like(tgt_ctx), where=tgt_norm > 0)
        combined = np.concatenate([src_unit, tgt_unit], axis=1)
        combined_norm = np.linalg.norm(combined, axis=1, keepdims=True)
        return np.divide(
            combined, combined_norm, out=np.zeros_like(combined), where=combined_norm > 0
        )

    def _query_unit(self, query: dict) -> np.ndarray:
        """Unit-norm retrieval key for a query source, in the same space as
        self._pool_unit (source embedding alone, or source blended with the
        query's own candidate-target context when use_target_context is set)."""
        row_idx = self._comp_row_idx.get((query["doc_id"], query["src_id"]))
        if row_idx is None:
            raise KeyError(f"No embedding found for query source {query!r}")

        query_vec = self._embeddings[row_idx]
        query_src_unit = query_vec / np.linalg.norm(query_vec)
        if not self.use_target_context:
            return query_src_unit
        doc_id = query["doc_id"]
        tgt_pairs = [(doc_id, tgt_id) for tgt_id in query.get("candidate_tgt_ids", [])]
        tgt_ctx = self._target_context_vec(tgt_pairs)
        return self._concat_and_renormalize(query_src_unit[None, :], tgt_ctx[None, :])[0]

    def select(self, query: dict, k: int) -> list[dict]:
        sims = self._pool_unit @ self._query_unit(query)
        order = np.argsort(-sims)

        if not self.ensure_balance:
            chosen = list(order[:k])
        else:
            window_size = self.pool_size if self.pool_size is not None else k + 5
            window = list(order[: min(window_size, len(order))])
            pos_in_window = [i for i in window if self._pool[i]["has_positive"]]
            neg_in_window = [i for i in window if not self._pool[i]["has_positive"]]
            if pos_in_window and neg_in_window:
                chosen = [pos_in_window[0], neg_in_window[0]]
                for i in window:
                    if len(chosen) >= k:
                        break
                    if i not in chosen:
                        chosen.append(i)
                chosen = chosen[:k]
            else:
                chosen = window[:k]
            chosen.sort(key=lambda i: -sims[i])

        self._record_selection(chosen, sims, "cosine_similarity")
        return [self._pool[i]["demo"] for i in chosen]


class BalancedKNNSelector(KNNSelector):
    """k-NN demo retrieval with an equal number of positive and negative demos.

    "Balanced" here describes the *label composition of the retrieved demo set*,
    not a rebalanced pool to sample from: for k shots this returns the
    ceil(k/2) nearest pool entries whose source has at least one gold link and
    the floor(k/2) nearest whose source has none, so `--num-shots 4` gives
    exactly 2 positive and 2 negative demos. Contrast
    `KNNSelector(ensure_balance=True)`, which only guarantees *one* demo of each
    class and fills the remaining slots by raw similarity, and can therefore
    return e.g. 3 positives and 1 negative at k=4.

    A "positive" demo is a source component with >= 1 gold-linked candidate in
    its window; a "negative" demo is a source whose whole candidate list is
    unlinked. Each class is ranked over the full pool (no similarity window),
    so a class quota is met even when that class is rare near the query. If one
    class cannot fill its quota, the shortfall is backfilled from the other in
    similarity order, so k demos are still delivered as long as the pool holds
    k entries at all.
    """

    def __init__(
        self,
        train_candidates: pd.DataFrame,
        embeddings: np.ndarray,
        index: pd.DataFrame,
        use_target_context: bool = False,
    ) -> None:
        super().__init__(
            train_candidates,
            embeddings,
            index,
            ensure_balance=True,
            use_target_context=use_target_context,
        )

    @staticmethod
    def class_quotas(k: int) -> tuple[int, int]:
        """(n_positive, n_negative) demos for k shots. Odd k gives the extra
        slot to the positive class, which is the rarer and more informative one
        under this task's ~1:75 link imbalance."""
        n_pos = (k + 1) // 2
        return n_pos, k - n_pos

    def select(self, query: dict, k: int) -> list[dict]:
        sims = self._pool_unit @ self._query_unit(query)
        order = np.argsort(-sims)
        n_pos, n_neg = self.class_quotas(k)

        positives = [i for i in order if self._pool[i]["has_positive"]]
        negatives = [i for i in order if not self._pool[i]["has_positive"]]
        chosen = positives[:n_pos] + negatives[:n_neg]
        if len(chosen) < k:
            picked = set(chosen)
            chosen += [i for i in order if i not in picked][: k - len(chosen)]
        chosen.sort(key=lambda i: -sims[i])

        self._record_selection(chosen, sims, "cosine_similarity")
        return [self._pool[i]["demo"] for i in chosen]


class MMRKNNSelector(KNNSelector):
    """k-NN demo retrieval with maximal marginal relevance reranking.

    The candidate pool is still source-embedding nearest neighbors, but the
    final k demos trade off query similarity against redundancy with already
    selected demos.
    """

    def __init__(
        self,
        train_candidates: pd.DataFrame,
        embeddings: np.ndarray,
        index: pd.DataFrame,
        ensure_balance: bool = True,
        mmr_lambda: float = 0.7,
        pool_size: int = 50,
    ) -> None:
        super().__init__(train_candidates, embeddings, index, ensure_balance=ensure_balance)
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1.")
        if pool_size <= 0:
            raise ValueError("pool_size must be positive.")
        self.mmr_lambda = mmr_lambda
        self.pool_size = pool_size

    def select(self, query: dict, k: int) -> list[dict]:
        query_sims = self._pool_unit @ self._query_unit(query)
        order = np.argsort(-query_sims)
        candidates = list(order[: min(max(k, self.pool_size), len(order))])

        chosen: list[int] = []
        if self.ensure_balance and k >= 2:
            pos_candidates = [i for i in candidates if self._pool[i]["has_positive"]]
            neg_candidates = [i for i in candidates if not self._pool[i]["has_positive"]]
            if pos_candidates and neg_candidates:
                chosen = [pos_candidates[0], neg_candidates[0]]

        if not chosen and candidates:
            chosen = [candidates[0]]

        remaining = [i for i in candidates if i not in chosen]
        while remaining and len(chosen) < k:
            chosen_units = self._pool_unit[np.array(chosen)]
            best_index = max(
                remaining,
                key=lambda i: (
                    self.mmr_lambda * query_sims[i]
                    - (1.0 - self.mmr_lambda) * float(np.max(chosen_units @ self._pool_unit[i]))
                ),
            )
            chosen.append(best_index)
            remaining.remove(best_index)

        chosen = chosen[:k]
        self._record_selection(chosen, query_sims, "cosine_similarity")
        return [self._pool[i]["demo"] for i in chosen]


class HybridKNNSelector(KNNSelector):
    """k-NN demo retrieval using source text similarity plus structural match."""

    def __init__(
        self,
        train_candidates: pd.DataFrame,
        embeddings: np.ndarray,
        index: pd.DataFrame,
        ensure_balance: bool = True,
        text_weight: float = 0.75,
        pool_size: int = 50,
    ) -> None:
        super().__init__(train_candidates, embeddings, index, ensure_balance=ensure_balance)
        if not 0.0 <= text_weight <= 1.0:
            raise ValueError("text_weight must be between 0 and 1.")
        if pool_size <= 0:
            raise ValueError("pool_size must be positive.")
        self.text_weight = text_weight
        self.pool_size = pool_size

    def select(self, query: dict, k: int) -> list[dict]:
        if "structure" not in query:
            raise KeyError("HybridKNNSelector requires query['structure'].")

        text_sims = self._pool_unit @ self._query_unit(query)
        text_order = np.argsort(-text_sims)
        candidates = list(text_order[: min(max(k, self.pool_size), len(text_order))])

        hybrid_sims = np.full(len(self._pool), -np.inf, dtype=float)
        for i in candidates:
            struct_sim = _structural_similarity(query["structure"], self._pool[i]["structure"])
            hybrid_sims[i] = self.text_weight * text_sims[i] + (1.0 - self.text_weight) * struct_sim
        order = sorted(candidates, key=lambda i: -hybrid_sims[i])

        if not self.ensure_balance:
            chosen = order[:k]
        else:
            pos_in_window = [i for i in order if self._pool[i]["has_positive"]]
            neg_in_window = [i for i in order if not self._pool[i]["has_positive"]]
            if pos_in_window and neg_in_window:
                chosen = [pos_in_window[0], neg_in_window[0]]
                for i in order:
                    if len(chosen) >= k:
                        break
                    if i not in chosen:
                        chosen.append(i)
                chosen = chosen[:k]
            else:
                chosen = order[:k]
            chosen.sort(key=lambda i: -hybrid_sims[i])

        self._record_selection(chosen, hybrid_sims, "hybrid_similarity")
        return [self._pool[i]["demo"] for i in chosen]


def build_query_candidate_structure(source_row, candidate_rows) -> dict:
    return _candidate_structure_from_query(source_row, candidate_rows)
