"""One-off: build W_small and W_large candidate pairs for train/test and save as parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import get_doc_ids, get_train_test_ids, load_components, load_edges
from src.data.pairs import build_candidate_pairs

_WINDOWS = [
    ("wsmall", 3, 7),
    ("wlarge", 6, 14),
    ("wchain", 100, 100),  # exceeds the max observed chain span (78) with margin
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-suffix", default="")
    parser.add_argument("--split-suffix", default="")
    parser.add_argument("--out-suffix", default="")
    args = parser.parse_args()

    components = load_components(f"data/raw/components_df{args.raw_suffix}.csv")
    edges = load_edges(f"data/raw/edges_df{args.raw_suffix}.csv")
    train_ids, test_ids = get_train_test_ids(
        f"data/train_ids{args.split_suffix}.txt",
        f"data/test_ids{args.split_suffix}.txt",
    )
    dev_ids = get_doc_ids(f"data/dev_ids{args.split_suffix}.txt")

    Path("data").mkdir(exist_ok=True)
    for name, window_neg, window_pos in _WINDOWS:
        for split_name, ids in [("train", train_ids), ("dev", dev_ids), ("test", test_ids)]:
            cands = build_candidate_pairs(components, edges, ids, window_neg, window_pos)
            out = f"data/candidates_{split_name}_{name}{args.out_suffix}.parquet"
            cands.to_parquet(out)
            print(f"{split_name} {name}: {len(cands)} rows, {cands.label.sum()} positive -> {out}")


if __name__ == "__main__":
    main()
