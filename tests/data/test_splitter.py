"""Tests for xape.data.splitter — written before implementation (TDD).

US-004 acceptance criteria:
  - Default split is 80/20; ratio is configurable.
  - User can provide pre-split datasets directly, bypassing the splitter.
    (The splitter is optional — callers may pass train/test directly to the
    optimizer without calling split() at all; that pattern is not tested here.)
  - Returns two disjoint subsets with no data leakage.
  - Test set is not exposed to Phases 3 or 4 during optimization.
    (Enforced at the optimizer entry point, not in the splitter itself.)
"""

import pytest

from xape.data.splitter import split

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ten_records() -> list[dict[str, str]]:
    """Ten synthetic records in the standard internal format."""
    return [{"input": f"input_{i}", "label": f"label_{i}"} for i in range(10)]


# ---------------------------------------------------------------------------
# Default 80/20 split
# ---------------------------------------------------------------------------

def test_default_split_gives_80_percent_train(ten_records: list[dict[str, str]]) -> None:
    train, _ = split(ten_records)
    assert len(train) == 8


def test_default_split_gives_20_percent_test(ten_records: list[dict[str, str]]) -> None:
    _, test = split(ten_records)
    assert len(test) == 2


# ---------------------------------------------------------------------------
# Configurable ratio
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test_ratio,n_train,n_test", [
    (0.3, 7, 3),
    (0.5, 5, 5),
], ids=["70_30", "50_50"])
def test_configurable_ratio(ten_records: list[dict[str, str]], test_ratio: float, n_train: int, n_test: int) -> None:
    train, test = split(ten_records, test_ratio=test_ratio)
    assert len(train) == n_train
    assert len(test) == n_test


# ---------------------------------------------------------------------------
# Disjoint subsets — no data leakage
# ---------------------------------------------------------------------------

def test_train_and_test_share_no_records(ten_records: list[dict[str, str]]) -> None:
    train, test = split(ten_records, seed=0)
    train_inputs = {r["input"] for r in train}
    test_inputs = {r["input"] for r in test}
    assert train_inputs.isdisjoint(test_inputs)


def test_every_record_appears_exactly_once(ten_records: list[dict[str, str]]) -> None:
    train, test = split(ten_records, seed=0)
    combined = train + test
    assert len(combined) == len(ten_records)
    assert sorted(r["input"] for r in combined) == sorted(
        r["input"] for r in ten_records
    )


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

def test_split_returns_lists_of_dicts(ten_records: list[dict[str, str]]) -> None:
    train, test = split(ten_records, seed=0)
    assert isinstance(train, list)
    assert isinstance(test, list)
    assert all(isinstance(r, dict) for r in train)
    assert all(isinstance(r, dict) for r in test)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_same_seed_produces_same_split(ten_records: list[dict[str, str]]) -> None:
    train_a, test_a = split(ten_records, seed=42)
    train_b, test_b = split(ten_records, seed=42)
    assert train_a == train_b
    assert test_a == test_b


def test_different_seeds_produce_different_splits(ten_records: list[dict[str, str]]) -> None:
    train_a, _ = split(ten_records, seed=0)
    train_b, _ = split(ten_records, seed=99)
    # Different seeds should (almost certainly) produce different orderings
    assert train_a != train_b


# ---------------------------------------------------------------------------
# shuffle=False
# ---------------------------------------------------------------------------

def test_shuffle_false_preserves_order(ten_records: list[dict[str, str]]) -> None:
    train, test = split(ten_records, shuffle=False)
    # With shuffle=False sklearn takes the last test_ratio fraction as test
    combined = train + test
    assert combined == ten_records


# ---------------------------------------------------------------------------
# Edge cases — all raise ValueError
# ---------------------------------------------------------------------------

def test_empty_dataset_raises_value_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        split([])


def test_single_record_default_ratio() -> None:
    # ceil(0.2 * 1) == 1 → test would take the only record, leaving train empty
    with pytest.raises(ValueError):
        split([{"input": "x", "label": "y"}])


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.1])
def test_invalid_ratio_raises_value_error(ten_records: list[dict[str, str]], ratio: float) -> None:
    with pytest.raises(ValueError, match="test_ratio"):
        split(ten_records, test_ratio=ratio)


def test_non_list_dataset_raises_type_error() -> None:
    with pytest.raises(TypeError):
        split("not a list")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Pre-split bypass (US-004)
# ---------------------------------------------------------------------------

def test_pre_split_returns_provided_train_and_test(ten_records: list[dict[str, str]]) -> None:
    pre_train = ten_records[:8]
    pre_test = ten_records[8:]
    train, test = split(ten_records, pre_split=(pre_train, pre_test))
    assert train is pre_train
    assert test is pre_test


def test_pre_split_bypasses_ratio(ten_records: list[dict[str, str]]) -> None:
    pre_train = ten_records[:3]
    pre_test = ten_records[3:]
    train, test = split(ten_records, test_ratio=0.2, pre_split=(pre_train, pre_test))
    assert len(train) == 3
    assert len(test) == 7


def test_pre_split_bypasses_seed_and_shuffle(ten_records: list[dict[str, str]]) -> None:
    pre_train = ten_records[:8]
    pre_test = ten_records[8:]
    train, test = split(ten_records, seed=0, shuffle=False, pre_split=(pre_train, pre_test))
    assert train == pre_train
    assert test == pre_test


def test_pre_split_skips_dataset_validation() -> None:
    pre_train = [{"input": "a", "label": "1"}]
    pre_test = [{"input": "b", "label": "2"}]
    train, test = split([], pre_split=(pre_train, pre_test))
    assert train == pre_train
    assert test == pre_test


def test_pre_split_returns_disjoint_subsets_when_caller_provides_disjoint() -> None:
    pre_train = [{"input": "a", "label": "1"}, {"input": "b", "label": "2"}]
    pre_test = [{"input": "c", "label": "3"}]
    train, test = split([], pre_split=(pre_train, pre_test))
    train_inputs = {r["input"] for r in train}
    test_inputs = {r["input"] for r in test}
    assert train_inputs.isdisjoint(test_inputs)
