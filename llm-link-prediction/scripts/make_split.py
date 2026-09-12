"""One-off: generate data/train_ids.txt, data/dev_ids.txt and data/test_ids.txt.

The final test set and the dev set are fixed document lists chosen by hand
(see email, 2026-07-17) rather than a random stratified split:

- test (8 docs): held out for the final evaluation only, never touched during
  prompt development.
- dev (8 docs): a fixed subset with a mix of long/short argumentative chains
  and a good number of attack relations, used to iterate on prompts cheaply
  before running the full LLM pipeline on train/test. Widened from 3 to 8 docs
  on 2026-09-01 (see email) to match the split used by parallel work on this
  corpus; the five added docs came out of train, which shrank 29 -> 24. Dev
  numbers from before that date were measured on the 3-doc set and are not
  comparable to anything measured after it.
- train (remaining docs): the demonstration pool for few-shot retrieval.
  Excludes both test and dev docs so dev results aren't contaminated by
  few-shot examples drawn from the same documents being evaluated.
"""
from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import pandas as pd

TEST_DOCS = [
    "A2010_NDSHT Nya Destination Stockholm Hotell & Teaterpaket AB v European Commission",
    "R2011_France Télécom SA v European Commission",
    "R2004_Italian Republic v Commission of the European Communities",
    "A2017_Ellinikos Chrysos AE Metalleion kai Viomichanias Chrysou v European Commission",
    "R2000_French Republic v Ladbroke Racing Ltd and Commission of the European Communitie",
    "R2004_Ramondín SA and Ramondín Cápsulas SA (C-186_02 P) and Territorio Histórico de Álava - Diputación Foral de Álava (C-188_02 P)",
    "R2016_European Commission v Hansestadt Lübeck",
    "A2018_Dirk Andres v European Commission",
]

DEV_DOCS = [
    "A2012_BNP Paribas and Banca Nazionale del Lavoro SpA (BNL) v European Commission",
    "R2010_AceaElectrabel Produzione SpA v European Commission",
    "R2015_European Commission v MOL Magyar Olaj- és Gázipari Nyrt",
    "R2004_Daewoo Electronics Manufacturing España SA and Territorio Histórico de Álava - Diputación Foral de Álava v Commission of the European Communities",
    "R2021_Prosegur Compañía de Seguridad SA, established in Madrid (Spain) v Commission",
    "R2011_European Commission v Kronoply GmbH & Co",
    "A2018_Commission v Spain",
    "A2016_European_Commission_v_World_Duty_Free",
]


def _resolve(names: list[str], norm_lookup: dict[str, str], label: str) -> list[str]:
    resolved = []
    for name in names:
        key = unicodedata.normalize("NFC", name)
        if key not in norm_lookup:
            raise ValueError(f"{label} doc not found in doc_stats.csv: {name!r}")
        resolved.append(norm_lookup[key])
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-stats", default="data/raw/doc_stats.csv")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    doc_stats = pd.read_csv(args.doc_stats)
    norm_lookup = {unicodedata.normalize("NFC", d): d for d in doc_stats.doc_id}

    test_ids = _resolve(TEST_DOCS, norm_lookup, "test")
    dev_ids = _resolve(DEV_DOCS, norm_lookup, "dev")

    held_out = set(test_ids) | set(dev_ids)
    train_ids = [d for d in doc_stats.doc_id if d not in held_out]

    assert len(test_ids) == 8, f"expected 8 test docs, got {len(test_ids)}"
    assert len(dev_ids) == 8, f"expected 8 dev docs, got {len(dev_ids)}"
    assert len(train_ids) == len(doc_stats) - 16, f"expected {len(doc_stats) - 16} train docs, got {len(train_ids)}"
    assert not (set(train_ids) & held_out), "train/dev/test overlap detected"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    train_path = out_dir / f"train_ids{args.suffix}.txt"
    dev_path = out_dir / f"dev_ids{args.suffix}.txt"
    test_path = out_dir / f"test_ids{args.suffix}.txt"
    train_path.write_text("\n".join(sorted(train_ids)) + "\n", encoding="utf-8")
    dev_path.write_text("\n".join(sorted(dev_ids)) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(sorted(test_ids)) + "\n", encoding="utf-8")

    print(f"train: {len(train_ids)} docs -> {train_path}")
    print(f"dev:   {len(dev_ids)} docs -> {dev_path}")
    print(f"test:  {len(test_ids)} docs -> {test_path}")


if __name__ == "__main__":
    main()
