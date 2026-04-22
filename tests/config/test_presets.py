"""Smoke tests for xape.config.presets.

US-006 acceptance criteria:
  - presets.basic, presets.standard, presets.complete are valid Config instances
  - Parameter values match the specification table
  - Each preset is importable directly from xape
"""

import xape
from xape.config.base import Config


def test_presets_importable_from_xape() -> None:
    assert hasattr(xape, "presets")
    assert hasattr(xape.presets, "basic")
    assert hasattr(xape.presets, "standard")
    assert hasattr(xape.presets, "complete")


def test_presets_are_config_instances() -> None:
    assert isinstance(xape.presets.basic, Config)
    assert isinstance(xape.presets.standard, Config)
    assert isinstance(xape.presets.complete, Config)


def test_basic_values() -> None:
    p = xape.presets.basic
    assert (
        p.max_depth,
        p.max_nodes,
        p.n_tolerance,
        p.max_branching_factor,
        p.case_level_analysis,
    ) == (5, 5, 2, 1, False)


def test_standard_values() -> None:
    p = xape.presets.standard
    assert (
        p.max_depth,
        p.max_nodes,
        p.n_tolerance,
        p.max_branching_factor,
        p.case_level_analysis,
    ) == (5, 20, 2, 2, True)


def test_complete_values() -> None:
    p = xape.presets.complete
    assert (
        p.max_depth,
        p.max_nodes,
        p.n_tolerance,
        p.max_branching_factor,
        p.case_level_analysis,
    ) == (6, 50, 3, 2, True)
