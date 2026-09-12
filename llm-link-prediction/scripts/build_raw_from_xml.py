"""Build raw CSV tables from annotated XML documents."""
from __future__ import annotations

import argparse
import html
import re
import unicodedata
from pathlib import Path

import pandas as pd


TAG_RE = re.compile(r"<(prem|conc)\b([^>]*)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
LINK_TYPES = ["SUP", "ATT", "INH", "SFF"]


def _doc_id(path: Path) -> str:
    return unicodedata.normalize("NFC", path.stem)


def _category(doc_id: str) -> str:
    if doc_id.startswith("A"):
        return "Appeal"
    if doc_id.startswith("R"):
        return "Ruling"
    raise ValueError(f"cannot infer category from doc_id: {doc_id}")


def _year(doc_id: str) -> int:
    match = re.match(r"^[AR](\d{4})_", doc_id)
    if not match:
        raise ValueError(f"cannot infer year from doc_id: {doc_id}")
    return int(match.group(1))


def _prefix(comp_id: str) -> str:
    match = re.match(r"([A-Za-z]+)", str(comp_id))
    return match.group(1) if match else ""


def _size_bucket(n_components: int) -> str:
    if n_components <= 48:
        return "small"
    if n_components <= 66:
        return "medium"
    return "large"


def _clean_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", "", raw)
    return html.unescape(text).strip()


def _split_links(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split("|") if item.strip()]


def parse_xml_dir(xml_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    component_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []

    xml_paths = sorted(p for p in xml_dir.iterdir() if p.suffix.lower() == ".xml")
    for path in xml_paths:
        doc_id = _doc_id(path)
        category = _category(doc_id)
        year = _year(doc_id)
        text = path.read_text(encoding="utf-8", errors="replace")

        for position, match in enumerate(TAG_RE.finditer(text)):
            tag_type = match.group(1).lower()
            attrs = dict(ATTR_RE.findall(match.group(2)))
            comp_id = attrs.get("ID")
            if not comp_id:
                raise ValueError(f"missing ID attribute in {path}")

            raw_links = {link_type: attrs.get(link_type, "") for link_type in LINK_TYPES}
            comp_text = _clean_text(match.group(3))
            component_rows.append(
                {
                    "doc_id": doc_id,
                    "category": category,
                    "year": year,
                    "comp_id": comp_id,
                    "tag_type": tag_type,
                    "doc_position": position,
                    "T": attrs.get("T", ""),
                    "S": attrs.get("S", ""),
                    "text": comp_text,
                    "text_len_chars": len(comp_text),
                    "text_len_words": len(comp_text.split()),
                    "SUP_raw": raw_links["SUP"],
                    "ATT_raw": raw_links["ATT"],
                    "INH_raw": raw_links["INH"],
                    "SFF_raw": raw_links["SFF"],
                    "has_reph": bool(attrs.get("REPH")),
                }
            )

            for link_type, raw_value in raw_links.items():
                for src_id in _split_links(raw_value):
                    edge_rows.append(
                        {
                            "doc_id": doc_id,
                            "src_id": src_id,
                            "tgt_id": comp_id,
                            "link_type": link_type,
                        }
                    )

    components = pd.DataFrame(component_rows)
    if components.empty:
        raise ValueError(f"no annotated components found under {xml_dir}")

    edges = pd.DataFrame(edge_rows)
    positions = components[["doc_id", "comp_id", "doc_position"]]
    edges = (
        edges.merge(
            positions.rename(columns={"comp_id": "src_id", "doc_position": "src_pos"}),
            on=["doc_id", "src_id"],
            how="left",
        )
        .merge(
            positions.rename(columns={"comp_id": "tgt_id", "doc_position": "tgt_pos"}),
            on=["doc_id", "tgt_id"],
            how="left",
        )
    )
    if edges[["src_pos", "tgt_pos"]].isna().any().any():
        bad = edges[edges[["src_pos", "tgt_pos"]].isna().any(axis=1)].head(10)
        raise ValueError(f"edge references missing components:\n{bad}")

    edges["src_pos"] = edges["src_pos"].astype(int)
    edges["tgt_pos"] = edges["tgt_pos"].astype(int)
    edges["positional_gap"] = edges["tgt_pos"] - edges["src_pos"]
    edges["is_forward"] = edges["positional_gap"] > 0
    edges["src_prefix"] = edges["src_id"].map(_prefix)
    edges["tgt_prefix"] = edges["tgt_id"].map(_prefix)
    edges["same_chain"] = edges["src_prefix"] == edges["tgt_prefix"]
    edges = edges[
        [
            "doc_id",
            "src_id",
            "tgt_id",
            "link_type",
            "src_pos",
            "tgt_pos",
            "positional_gap",
            "is_forward",
            "src_prefix",
            "tgt_prefix",
            "same_chain",
        ]
    ].sort_values(["doc_id", "tgt_pos", "src_pos", "link_type"], ignore_index=True)

    stats_rows = []
    for doc_id, group in components.groupby("doc_id", sort=True):
        n_components = len(group)
        n_prems = int((group["tag_type"] == "prem").sum())
        n_concs = int((group["tag_type"] == "conc").sum())
        doc_edges = edges[edges["doc_id"] == doc_id]
        n_candidate_pairs = n_components * (n_components - 1)
        stats_rows.append(
            {
                "doc_id": doc_id,
                "n_components": n_components,
                "n_prems": n_prems,
                "n_concs": n_concs,
                "category": group["category"].iloc[0],
                "year": int(group["year"].iloc[0]),
                "n_edges": len(doc_edges),
                "n_sup": int((doc_edges["link_type"] == "SUP").sum()),
                "n_att": int((doc_edges["link_type"] == "ATT").sum()),
                "n_inh": int((doc_edges["link_type"] == "INH").sum()),
                "n_sff": int((doc_edges["link_type"] == "SFF").sum()),
                "n_candidate_pairs": n_candidate_pairs,
                "link_density": len(doc_edges) / n_candidate_pairs if n_candidate_pairs else 0.0,
                "prem_to_conc_ratio": n_prems / n_concs if n_concs else float("inf"),
                "size_bucket": _size_bucket(n_components),
            }
        )

    doc_stats = pd.DataFrame(stats_rows)
    components = components[
        [
            "doc_id",
            "category",
            "year",
            "comp_id",
            "tag_type",
            "doc_position",
            "T",
            "S",
            "text",
            "text_len_chars",
            "text_len_words",
            "SUP_raw",
            "ATT_raw",
            "INH_raw",
            "SFF_raw",
            "has_reph",
        ]
    ].sort_values(["doc_id", "doc_position"], ignore_index=True)

    return components, edges, doc_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml-dir", default="legal_document")
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    components, edges, doc_stats = parse_xml_dir(Path(args.xml_dir))
    components.to_csv(out_dir / f"components_df{args.suffix}.csv", index=False)
    edges.to_csv(out_dir / f"edges_df{args.suffix}.csv", index=False)
    doc_stats.to_csv(out_dir / f"doc_stats{args.suffix}.csv", index=False)

    print(f"components: {len(components)} -> {out_dir / f'components_df{args.suffix}.csv'}")
    print(f"edges:      {len(edges)} -> {out_dir / f'edges_df{args.suffix}.csv'}")
    print(f"doc_stats:  {len(doc_stats)} -> {out_dir / f'doc_stats{args.suffix}.csv'}")


if __name__ == "__main__":
    main()
