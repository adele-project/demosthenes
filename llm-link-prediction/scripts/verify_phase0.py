import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_components, load_edges, get_train_test_ids, get_doc_ids
import pandas as pd

comps = load_components()
edges = load_edges()
train_ids, test_ids = get_train_test_ids("data/train_ids.txt", "data/test_ids.txt")
dev_ids = get_doc_ids("data/dev_ids.txt")
assert len(train_ids) == 24 and len(dev_ids) == 8 and len(test_ids) == 8
assert not set(train_ids) & set(dev_ids) & set(test_ids)
assert not set(dev_ids) & set(test_ids)

for path, min_pos in [
    ("data/candidates_dev_wsmall.parquet", 350),   # ~443 positives (8-doc dev, 2026-09-01)
    ("data/candidates_dev_wlarge.parquet", 400),   # ~508 positives
    ("data/candidates_dev_wchain.parquet", 450),   # ~561 positives
    ("data/candidates_test_wsmall.parquet", 300),  # ~406 positives
    ("data/candidates_test_wlarge.parquet", 350),  # ~468 positives
]:
    cands = pd.read_parquet(path)
    assert set(cands.columns) >= {"doc_id", "src_id", "tgt_id", "label", "src_text", "tgt_text", "src_tag_type", "tgt_tag_type"}
    assert cands.label.sum() > min_pos, f"{path}: too few positives"

from src.llm.client import LLMClient
from src.eval.metrics import compute_metrics, MetricResult
print("Phase 0 OK — shared layer verified")
