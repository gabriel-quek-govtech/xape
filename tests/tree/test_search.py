"""Tests verifying no partial node execution after budget is exhausted in tree/search.py."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from xape.config.base import Config
from xape.cost.tracker import BudgetExceededError, CostTracker
from xape.storage.schema import NodeResult
from xape.tree.search import search


@pytest.fixture
def config() -> Config:
    return Config(
        max_depth=3,
        max_nodes=10,
        budget=100.0,
        n_tolerance=2,
        max_branching_factor=2,
        case_level_analysis=False,
    )


@pytest.fixture
def records() -> list[dict[str, str]]:
    return [{"input": "q1", "label": "a1"}]


def _make_node_result(
    node_id: str,
    system_prompt: str,
    performance: float,
    child_prompts: list[str] | None = None,
    cost_usd: float = 0.08,
) -> NodeResult:
    return NodeResult(
        node_id=node_id,
        parent_id=None,
        depth=0,
        system_prompt=system_prompt,
        performance=performance,
        cost_usd=cost_usd,
        timestamp=datetime.now(),
        systemic_issues="Issues",
        case_level_error_analysis=None,
        explanations="Explanations",
        updated_system_prompts=child_prompts or [],
        failed_phase=None,
        failure_reason=None,
    )


class TestBudgetExhaustionNoPartialExecution:
    """Verify no phase functions run for a node when budget is exhausted before it starts."""

    def test_no_phases_called_when_budget_exhausted_on_first_node(
        self,
        config: Config,
        records: list[dict[str, str]],
    ) -> None:
        """Budget exhausted before any node runs: no phases called, search returns initial prompt."""
        exhausted_tracker = MagicMock(spec=CostTracker)
        exhausted_tracker.assert_can_afford.side_effect = BudgetExceededError(
            "Budget exhausted"
        )
        exhausted_tracker.total_cost_usd = 0.0

        with (
            patch("xape.tree.search.CostTracker", return_value=exhausted_tracker),
            patch("xape.tree.search.run_node") as mock_run_node,
            patch("xape.tree.node.run") as mock_runner,
            patch("xape.tree.node.evaluate") as mock_evaluator,
            patch("xape.tree.node.analyze") as mock_analyzer,
            patch("xape.tree.node.enhance") as mock_enhancer,
        ):
            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(
                initial_system_prompt="Initial prompt",
                train_records=records,
                metric=MagicMock(return_value=0.5),
                adapter=MagicMock(),
                optimizer=MagicMock(),
                config=config,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        mock_run_node.assert_not_called()
        mock_runner.assert_not_called()
        mock_evaluator.assert_not_called()
        mock_analyzer.assert_not_called()
        mock_enhancer.assert_not_called()

        assert best_prompt == "Initial prompt"
        assert best_node is None
        assert failed_branches == []

    def test_no_phases_called_for_next_node_when_budget_exhausted_mid_search(
        self,
        config: Config,
        records: list[dict[str, str]],
    ) -> None:
        """Budget exhausted after first node: second node's phases never run, best result returned."""
        # budget=0.05; first node costs 0.08 → recorded total becomes 0.08
        # child avg_estimated=0.08 → projected 0.16 > 0.05 → BudgetExceededError
        config.budget = 0.05

        first_node_result = _make_node_result(
            "node_0",
            "Root prompt",
            0.80,
            child_prompts=["Child prompt"],
            cost_usd=0.08,
        )

        with (
            patch("xape.tree.search.run_node") as mock_run_node,
            patch("xape.tree.node.run") as mock_runner,
            patch("xape.tree.node.evaluate") as mock_evaluator,
            patch("xape.tree.node.analyze") as mock_analyzer,
            patch("xape.tree.node.enhance") as mock_enhancer,
        ):
            mock_run_node.return_value = first_node_result

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(
                initial_system_prompt="Root prompt",
                train_records=records,
                metric=MagicMock(return_value=0.5),
                adapter=MagicMock(),
                optimizer=MagicMock(),
                config=config,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        # run_node called once for root; budget check blocks the child before run_node
        assert mock_run_node.call_count == 1
        # Phase functions never reached since run_node is the mocked boundary
        mock_runner.assert_not_called()
        mock_evaluator.assert_not_called()
        mock_analyzer.assert_not_called()
        mock_enhancer.assert_not_called()

        assert best_prompt == "Root prompt"
        assert best_node is not None
        assert best_node.performance == 0.80
        assert failed_branches == []
