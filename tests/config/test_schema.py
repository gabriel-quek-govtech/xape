"""Validation tests for xape.config.schema.Config.

US-005 acceptance criteria:
  - Config dataclass has all required fields: max_depth, max_nodes, budget,
    n_tolerance, max_branching_factor, case_level_analysis.
  - All fields have correct types; invalid values raise a clear error.
"""

from typing import Any

import pytest

from xape.config.base import Config

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def valid_config(**overrides: Any) -> Config:
    defaults = dict(
        max_depth=5,
        max_nodes=20,
        budget=1.0,
        n_tolerance=2,
        max_branching_factor=2,
        case_level_analysis=True,
    )
    return Config(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_valid_config_instantiates() -> None:
    cfg = valid_config()
    assert cfg.max_depth == 5
    assert cfg.max_nodes == 20
    assert cfg.budget == 1.0
    assert cfg.n_tolerance == 2
    assert cfg.max_branching_factor == 2
    assert cfg.case_level_analysis is True


def test_budget_accepts_integer() -> None:
    cfg = valid_config(budget=10)
    assert cfg.budget == 10


# ---------------------------------------------------------------------------
# Positive-int fields: zero and negative raise ValueError
# ---------------------------------------------------------------------------

_POSITIVE_INT_FIELDS = (
    "max_depth",
    "max_nodes",
    "n_tolerance",
    "max_branching_factor",
)


@pytest.mark.parametrize("field", _POSITIVE_INT_FIELDS)
def test_zero_raises_value_error(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        valid_config(**{field: 0})


@pytest.mark.parametrize("field", _POSITIVE_INT_FIELDS)
def test_negative_raises_value_error(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        valid_config(**{field: -1})


@pytest.mark.parametrize("field", _POSITIVE_INT_FIELDS)
def test_float_raises_type_error(field: str) -> None:
    with pytest.raises(TypeError, match=field):
        valid_config(**{field: 1.5})


@pytest.mark.parametrize("field", _POSITIVE_INT_FIELDS)
def test_bool_raises_type_error(field: str) -> None:
    with pytest.raises(TypeError, match=field):
        valid_config(**{field: True})


# ---------------------------------------------------------------------------
# budget validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 0.0, -1, -1.0])
def test_budget_non_positive_raises_value_error(value: float) -> None:
    with pytest.raises(ValueError, match="budget"):
        valid_config(budget=value)


@pytest.mark.parametrize("value", ["10", True, None])
def test_budget_wrong_type_raises_type_error(value: Any) -> None:
    with pytest.raises(TypeError, match="budget"):
        valid_config(budget=value)


# ---------------------------------------------------------------------------
# case_level_analysis validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1, 0, "True", None])
def test_case_level_analysis_non_bool_raises_type_error(value: Any) -> None:
    with pytest.raises(TypeError, match="case_level_analysis"):
        valid_config(case_level_analysis=value)
