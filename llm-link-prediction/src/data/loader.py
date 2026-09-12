from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_components(path: str = "data/raw/components_df.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_edges(path: str = "data/raw/edges_df.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def get_train_test_ids(train_path: str, test_path: str) -> tuple[list[str], list[str]]:
    train_ids = _read_ids(train_path)
    test_ids = _read_ids(test_path)
    return train_ids, test_ids


def get_doc_ids(path: str) -> list[str]:
    return _read_ids(path)


def _read_ids(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]
