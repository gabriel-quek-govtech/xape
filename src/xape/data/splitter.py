"""Train/test splitter for xape datasets.

Standard internal format: list[dict] where each dict has at minimum "input" and
"label" keys, matching the output of xape.data.loader.load.
"""

from __future__ import annotations

import random
from typing import Any


def split(
    dataset: list[dict[str, Any]],
    *,
    test_ratio: float = 0.2,
    seed: int | None = None,
    shuffle: bool = True,
    pre_split: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train, test) — two disjoint subsets covering every record.

    Args:
        dataset:    Records in standard internal format.
        test_ratio: Fraction of records allocated to the test set. Must be in
                    the open interval (0.0, 1.0). Default 0.2 (80/20 split).
        seed:       Random seed for reproducibility. Default None (non-deterministic).
        shuffle:    Whether to shuffle before splitting. Default True.
        pre_split:  Optional (train, test) tuple. If provided, returned as-is;
                    all other parameters are ignored.

    Returns:
        (train, test) — both list[dict], disjoint, covering all records.

    Raises:
        TypeError:  if dataset is not a list.
        ValueError: if dataset is empty, or test_ratio is not in (0.0, 1.0).
    """
    if pre_split is not None:
        return pre_split

    if not isinstance(dataset, list):
        raise TypeError(f"dataset must be a list, got {type(dataset).__name__!r}")

    if len(dataset) == 0:
        raise ValueError("dataset must not be empty")

    if not (0.0 < test_ratio < 1.0):
        raise ValueError(
            f"test_ratio must be in the open interval (0.0, 1.0), got {test_ratio}"
        )

    data = list(dataset)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)
    n_test = round(len(data) * test_ratio)
    if n_test < 1 or n_test >= len(data):
        raise ValueError(
            f"Split produces an empty train or test set "
            f"({len(data)} records, test_ratio={test_ratio})"
        )
    return data[:-n_test], data[-n_test:]
