"""Mine and curate full-chain few-shot demonstrations for the F3 chain-
reconstruction LLM prompt.

Two-phase, human-reviewed workflow (train split only -- dev/test stay clean):

  shortlist  Print ranked candidate chains (by size, link-type diversity, and
             fan-out) for a human to eyeball and pick from.
  build      Snapshot chosen chains (full component list + full gold link
             list) verbatim into data/fewshot_chain_demos.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data.loader import get_doc_ids, load_components, load_edges
from src.features.build_features import chain_prefix

pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

DEFAULT_OUT = "data/fewshot_chain_demos.json"


def _train_chain_summary(components: pd.DataFrame, edges: pd.DataFrame, train_ids: list[str]) -> pd.DataFrame:
    comps = components[components.doc_id.isin(train_ids)].copy()
    comps["chain"] = comps.comp_id.map(chain_prefix)
    doc_edges = edges[edges.doc_id.isin(train_ids)].copy()
    doc_edges["chain"] = doc_edges.src_id.map(chain_prefix)

    rows = []
    for (doc_id, chain), group in comps.groupby(["doc_id", "chain"], sort=False):
        chain_edges = doc_edges[(doc_edges.doc_id == doc_id) & (doc_edges.chain == chain)]
        link_type_counts = chain_edges.link_type.value_counts().to_dict()
        fanout = chain_edges.groupby("src_id").size()
        rows.append(
            {
                "doc_id": doc_id,
                "chain_prefix": chain,
                "n_components": len(group),
                "n_edges": len(chain_edges),
                "link_type_counts": link_type_counts,
                "has_non_sup": any(lt != "SUP" for lt in link_type_counts),
                "max_fanout": int(fanout.max()) if len(fanout) else 0,
                "total_chars": int(group.text.fillna("").str.len().sum()),
            }
        )
    return pd.DataFrame(rows)


def cmd_shortlist(args: argparse.Namespace) -> None:
    components = load_components()
    edges = load_edges()
    train_ids = get_doc_ids("data/train_ids.txt")
    chains = _train_chain_summary(components, edges, train_ids)
    chains = chains[(chains.n_components >= args.min_size) & (chains.n_components <= args.max_size)]
    chains = chains.sort_values(["has_non_sup", "max_fanout", "n_edges"], ascending=[False, False, False])

    shown = chains.head(args.top_k)
    print(f"=== Candidate chains (top {len(shown)} of {len(chains)}) ===")
    print(
        shown[
            ["doc_id", "chain_prefix", "n_components", "n_edges", "max_fanout", "has_non_sup", "total_chars"]
        ].to_string(index=False)
    )

    for _, row in shown.iterrows():
        print(
            f"\n--- {row.doc_id} :: chain {row.chain_prefix} "
            f"(n_components={row.n_components}, n_edges={row.n_edges}, "
            f"max_fanout={row.max_fanout}, link_types={row.link_type_counts}) ---"
        )
        doc_comps = components[
            (components.doc_id == row.doc_id) & (components.comp_id.map(chain_prefix) == row.chain_prefix)
        ].sort_values("doc_position")
        doc_edges = edges[(edges.doc_id == row.doc_id) & (edges.src_id.map(chain_prefix) == row.chain_prefix)]
        comp_ids = doc_comps.comp_id.tolist()
        index_by_id = {comp_id: i + 1 for i, comp_id in enumerate(comp_ids)}
        for i, comp in enumerate(doc_comps.itertuples(index=False), start=1):
            print(f'  {i}. ({comp.comp_id}, {comp.tag_type}): "{comp.text}"')
        print("  gold links (local indices):")
        for edge in doc_edges.itertuples(index=False):
            src_i = index_by_id.get(edge.src_id)
            tgt_i = index_by_id.get(edge.tgt_id)
            print(f"    [{src_i}, {tgt_i}]  ({edge.src_id} -> {edge.tgt_id}, {edge.link_type})")


def cmd_build(args: argparse.Namespace) -> None:
    components = load_components()
    edges = load_edges()
    train_ids = get_doc_ids("data/train_ids.txt")

    picks = [tuple(p.split(":")) for p in args.chains.split(",")]
    if len(set(picks)) != len(picks):
        raise ValueError(f"Duplicate chain in --chains: {picks}")

    demos = []
    for doc_id, prefix in picks:
        if doc_id not in train_ids:
            raise ValueError(f"{doc_id} is not in the train split")
        doc_comps = components[
            (components.doc_id == doc_id) & (components.comp_id.map(chain_prefix) == prefix)
        ].sort_values("doc_position")
        if doc_comps.empty:
            raise ValueError(f"No components found for {doc_id}:{prefix}")
        doc_edges = edges[(edges.doc_id == doc_id) & (edges.src_id.map(chain_prefix) == prefix)]

        comp_ids = doc_comps.comp_id.tolist()
        index_by_id = {comp_id: i + 1 for i, comp_id in enumerate(comp_ids)}
        component_records = [
            {
                "comp_id": comp.comp_id,
                "tag_type": comp.tag_type,
                "T": None if pd.isna(comp.T) else comp.T,
                "S": None if pd.isna(comp.S) else comp.S,
                "text": comp.text,
            }
            for comp in doc_comps.itertuples(index=False)
        ]
        links = sorted(
            {
                (index_by_id[edge.src_id], index_by_id[edge.tgt_id])
                for edge in doc_edges.itertuples(index=False)
                if edge.src_id in index_by_id and edge.tgt_id in index_by_id and edge.src_id != edge.tgt_id
            }
        )
        link_type_counts = doc_edges.link_type.value_counts().to_dict()

        demos.append(
            {
                "doc_id": doc_id,
                "chain_prefix": prefix,
                "n_components": len(component_records),
                "n_links": len(links),
                "link_type_counts": link_type_counts,
                "components": component_records,
                "links": [list(pair) for pair in links],
            }
        )

    for demo in demos:
        if demo["n_components"] < 2 or demo["n_links"] < 1:
            raise ValueError(f"{demo['doc_id']}:{demo['chain_prefix']} has too few components/links for a demo")

    payload = {
        "source": "train",
        "mined_with": "scripts/mine_fewshot_chain_demos.py build",
        "demos": demos,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {len(demos)} chain demos to {out_path}")
    for demo in demos:
        print(
            f"  {demo['doc_id']}:{demo['chain_prefix']} -- "
            f"n_components={demo['n_components']} n_links={demo['n_links']} "
            f"link_types={demo['link_type_counts']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    shortlist = subparsers.add_parser("shortlist", help="Print ranked candidate chains from train.")
    shortlist.add_argument("--min-size", type=int, default=6)
    shortlist.add_argument("--max-size", type=int, default=20)
    shortlist.add_argument("--top-k", type=int, default=10)
    shortlist.set_defaults(func=cmd_shortlist)

    build = subparsers.add_parser("build", help="Snapshot chosen chains into data/fewshot_chain_demos.json.")
    build.add_argument("--chains", required=True, help="Comma-separated doc_id:chain_prefix pairs, in prompt order.")
    build.add_argument("--out", default=DEFAULT_OUT)
    build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
