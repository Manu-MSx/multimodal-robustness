"""Definitions extracted from the N24News population and split notebook. See the input-source index."""

from __future__ import annotations

import numpy as np

import sklearn

from sklearn.model_selection import StratifiedGroupKFold

def assign_project_split(
    records: list[dict[str, object]],
    component_by_sample_id: dict[str, str],
    category_to_id: dict[str, int],
) -> dict[str, str]:
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError(f"D3-007 requires scikit-learn==1.7.2, found {sklearn.__version__}")
    sample_ids = [str(record["article_id"]) for record in records]
    y = np.asarray([category_to_id[str(record["category"])] for record in records], dtype=np.int64)
    groups = np.asarray([component_by_sample_id[sample_id] for sample_id in sample_ids], dtype=object)
    x_placeholder = np.zeros((len(records), 1), dtype=np.uint8)
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    fold_by_index = np.full(len(records), -1, dtype=np.int8)
    for fold_id, (_, test_indices) in enumerate(splitter.split(x_placeholder, y, groups)):
        if fold_id >= 10:
            raise AssertionError("unexpected extra fold")
        if np.any(fold_by_index[test_indices] != -1):
            raise AssertionError("record assigned to more than one fold")
        fold_by_index[test_indices] = fold_id
    if np.any(fold_by_index < 0):
        raise AssertionError("record missing a fold assignment")
    split_by_sample_id = {}
    for index, sample_id in enumerate(sample_ids):
        fold_id = int(fold_by_index[index])
        split_by_sample_id[sample_id] = "validation" if fold_id == 0 else "test" if fold_id == 1 else "train"
    return split_by_sample_id
