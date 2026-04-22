"""Tests for tree search DFS traversal with termination logic."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from xape.adapters.base import AdapterUsage
from xape.config.base import Config
from xape.optimizers.openai import OptimizerUsage
from xape.storage.schema import NodeResult
from xape.tree.search import search


@pytest.fixture
def config() -> Config:
    """A test config."""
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
    """Test records."""
    return [
        {"input": "q1", "label": "correct1"},
        {"input": "q2", "label": "correct2"},
    ]



@pytest.fixture
def mock_adapter() -> MagicMock:
    """Mock task LLM adapter."""
    adapter = MagicMock()
    adapter.model = "gpt-4o-mini"
    adapter.return_value = (
        ["output1", "output2"],
        AdapterUsage(input_tokens=0, output_tokens=0),
    )
    return adapter


@pytest.fixture
def mock_metric() -> MagicMock:
    """Mock evaluator metric."""
    metric = MagicMock()
    metric.return_value = 0.85
    return metric


@pytest.fixture
def mock_optimizer() -> MagicMock:
    """Mock optimizer LLM."""
    optimizer = MagicMock()
    optimizer.optimizer_config = MagicMock()
    optimizer.optimizer_config.model = "gpt-4o-mini"
    optimizer.analyze.return_value = (
        {"systemic_issues": "Some issues found.", "case_level_error_analysis": None},
        OptimizerUsage(input_tokens=0, output_tokens=0),
    )
    optimizer.enhance.return_value = (
        {
            "explanations": "Strategy 1: improve clarity.",
            "updated_system_prompts": ["Improved prompt 1"],
        },
        OptimizerUsage(input_tokens=0, output_tokens=0),
    )
    return optimizer


def make_node_result(
    node_id: str,
    system_prompt: str,
    performance: float,
    parent_id: str | None = None,
    depth: int = 0,
    updated_system_prompts: list[str] | None = None,
    cost_usd: float = 0.05,
    failed_phase: int | None = None,
    failure_reason: str | None = None,
) -> NodeResult:
    """Factory to create test NodeResult."""
    return NodeResult(
        node_id=node_id,
        parent_id=parent_id,
        depth=depth,
        system_prompt=system_prompt,
        performance=performance,
        cost_usd=cost_usd,
        timestamp=datetime.now(),
        systemic_issues="Issues" if failed_phase is None else None,
        case_level_error_analysis=None,
        explanations="Exp" if failed_phase is None else None,
        updated_system_prompts=updated_system_prompts or [],
        failed_phase=failed_phase,
        failure_reason=failure_reason,
    )


class TestSearchBasics:
    """Test basic search functionality."""

    def test_search_returns_best_prompt(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search returns the best prompt found."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result(
                "node_0", "Initial prompt", 0.80
            )

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Initial prompt",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Initial prompt"

    def test_search_explores_child_nodes(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search explores child nodes from updated_system_prompts."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root prompt",
                    0.75,
                    updated_system_prompts=["Child1", "Child2"],
                ),
                make_node_result("node_1", "Child1", 0.85, parent_id="node_0", depth=1),
                make_node_result("node_2", "Child2", 0.80, parent_id="node_0", depth=1),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root prompt",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Child1"
            assert mock_run_node.call_count == 3

    def test_search_returns_best_prompt_across_tree(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search returns best prompt even if root is worse than children."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0", "Root", 0.60, updated_system_prompts=["Better"]
                ),
                make_node_result("node_1", "Better", 0.95, parent_id="node_0", depth=1),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Better"


class TestTerminationMaxDepth:
    """Test max_depth termination."""

    def test_terminates_at_max_depth(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search stops exploring when max_depth is reached."""
        config.max_depth = 1

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0", "Root", 0.80, updated_system_prompts=["Child"]
                ),
                make_node_result(
                    "node_1",
                    "Child",
                    0.90,
                    parent_id="node_0",
                    depth=1,
                    updated_system_prompts=["GrandChild"],
                ),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Child"
            assert mock_run_node.call_count == 2


class TestTerminationMaxNodes:
    """Test max_nodes termination."""

    def test_terminates_at_max_nodes(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search stops when max_nodes is reached."""
        config.max_nodes = 2

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root",
                    0.80,
                    updated_system_prompts=["Child1", "Child2"],
                ),
                make_node_result("node_1", "Child1", 0.85, parent_id="node_0", depth=1),
            ]

            _, _, _, _, _ = search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
            )

            assert mock_run_node.call_count == 2


class TestTerminationBudget:
    """Test budget termination."""

    def test_terminates_when_budget_exceeded(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search stops when next node would exceed budget."""
        config.budget = 0.10

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root",
                    0.80,
                    updated_system_prompts=["Child"],
                    cost_usd=0.08,
                ),
                make_node_result(
                    "node_1",
                    "Child",
                    0.90,
                    parent_id="node_0",
                    depth=1,
                    cost_usd=0.08,
                ),
            ]

            _, _, _, _, _ = search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
            )

            assert mock_run_node.call_count == 1


    def test_budget_halt_returns_best_result(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Budget exhaustion halts search cleanly and returns best result, not an error."""
        config.budget = 0.05  # Very low: root costs 0.04, child would push total to 0.08

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root",
                    0.80,
                    updated_system_prompts=["Child"],
                    cost_usd=0.04,
                ),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, budget_exhausted = search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        assert best_prompt == "Root"
        assert best_node is not None
        assert best_node.performance == 0.80
        assert mock_run_node.call_count == 1
        assert failed_branches == []
        assert budget_exhausted is True


class TestTerminationNTolerance:
    """Test n_tolerance termination."""

    def test_terminates_on_no_improvement_n_tolerance(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search stops exploring a path when no improvement for n_tolerance levels."""
        config.n_tolerance = 1

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0", "Root", 0.80, updated_system_prompts=["Child"]
                ),
                make_node_result(
                    "node_1",
                    "Child",
                    0.75,
                    parent_id="node_0",
                    depth=1,
                    updated_system_prompts=["GrandChild"],
                ),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert mock_run_node.call_count == 2
            assert best_prompt == "Root"


class TestEmptyPrompts:
    """Test handling of empty updated_system_prompts."""

    def test_handles_empty_updated_prompts(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search handles leaf nodes with empty updated_system_prompts."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result("node_0", "Root", 0.80)

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Root"
            assert mock_run_node.call_count == 1


class TestErrorHandling:
    """Test error handling in search."""

    def test_root_node_error_propagates(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Root node errors propagate and fail the entire search."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = RuntimeError("Root node failed")

            with pytest.raises(RuntimeError, match="Root node failed"):
                search(
                    initial_system_prompt="Root",
                    train_records=records,
                    metric=mock_metric,
                    adapter=mock_adapter,
                    optimizer=mock_optimizer,
                    config=config,
                )

    def test_child_node_error_caught_continues_search(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Child node errors are caught and search continues with other branches."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            # Root succeeds, first child fails, second child succeeds
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root",
                    0.80,
                    updated_system_prompts=["Child1", "Child2"],
                ),
                RuntimeError("Child 1 failed"),  # First child fails
                make_node_result("node_2", "Child2", 0.90, parent_id="node_0", depth=1),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            # Should continue and return Child2 (best of non-erroneous nodes)
            assert best_prompt == "Child2"
            # Should have attempted 3 nodes
            assert mock_run_node.call_count == 3

    def test_all_children_fail_returns_best_ancestor(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """If all children fail, returns best ancestor node."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            # Root succeeds with 2 children, both fail
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Root",
                    0.85,
                    updated_system_prompts=["Child1", "Child2"],
                ),
                RuntimeError("Child 1 failed"),
                RuntimeError("Child 2 failed"),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Root",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            # Should return root (only successful node)
            assert best_prompt == "Root"


class TestComplexTree:
    """Test complex tree traversal scenarios."""

    def test_dfs_explores_first_path_completely(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """Search uses DFS to explore first path completely before backtracking."""
        config.max_nodes = 100
        config.max_depth = 10

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result(
                    "node_0",
                    "Prompt0",
                    0.80,
                    updated_system_prompts=["Prompt1", "Prompt4"],
                ),
                make_node_result(
                    "node_1",
                    "Prompt1",
                    0.85,
                    parent_id="node_0",
                    depth=1,
                    updated_system_prompts=["Prompt2", "Prompt3"],
                ),
                make_node_result(
                    "node_2", "Prompt2", 0.90, parent_id="node_1", depth=2
                ),
                make_node_result(
                    "node_3", "Prompt3", 0.88, parent_id="node_1", depth=2
                ),
                make_node_result(
                    "node_4", "Prompt4", 0.82, parent_id="node_0", depth=1
                ),
            ]

            best_prompt, best_node, total_cost_usd, failed_branches, _ = search(


                initial_system_prompt="Prompt0",


                train_records=records,


                metric=mock_metric,


                adapter=mock_adapter,


                optimizer=mock_optimizer,


                config=config,


                run_id="test_run",


                runs_dir="/tmp/test_runs",


            )

            assert best_prompt == "Prompt2"
            assert mock_run_node.call_count == 5


class TestErrorDetectorAndPreprocessor:
    """Test that error_detector and preprocessor are forwarded to run_node."""

    def test_error_detector_forwarded_to_run_node(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() forwards error_detector to run_node()."""
        error_detector = MagicMock(return_value=False)

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result("node_0", "Root", 0.80)

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                error_detector=error_detector,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        call_kwargs = mock_run_node.call_args.kwargs
        assert call_kwargs.get("error_detector") is error_detector

    def test_preprocessor_forwarded_to_run_node(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() forwards preprocessor to run_node()."""
        preprocessor = MagicMock(side_effect=lambda x: x)

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result("node_0", "Root", 0.80)

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                preprocessor=preprocessor,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        call_kwargs = mock_run_node.call_args.kwargs
        assert call_kwargs.get("preprocessor") is preprocessor

    def test_both_forwarded_to_every_run_node_call(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() forwards both to every run_node() call, including children."""
        error_detector = MagicMock(return_value=False)
        preprocessor = MagicMock(side_effect=lambda x: x)

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result("node_0", "Root", 0.80, updated_system_prompts=["Child"]),
                make_node_result("node_1", "Child", 0.85, parent_id="node_0", depth=1),
            ]

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                error_detector=error_detector,
                preprocessor=preprocessor,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        assert mock_run_node.call_count == 2
        for call in mock_run_node.call_args_list:
            assert call.kwargs.get("error_detector") is error_detector
            assert call.kwargs.get("preprocessor") is preprocessor

    def test_defaults_to_none_when_not_provided(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() passes None for error_detector and preprocessor when not provided."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result("node_0", "Root", 0.80)

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        call_kwargs = mock_run_node.call_args.kwargs
        assert call_kwargs.get("error_detector") is None
        assert call_kwargs.get("preprocessor") is None


class TestProgressCallbackThreading:
    """Test that search() threads on_progress through to run_node()."""

    def test_on_progress_forwarded_to_run_node(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() passes on_progress to every run_node() call."""
        callback = MagicMock()

        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.side_effect = [
                make_node_result("node_0", "Root", 0.80, updated_system_prompts=["Child"]),
                make_node_result("node_1", "Child", 0.85, parent_id="node_0", depth=1),
            ]

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                on_progress=callback,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        assert mock_run_node.call_count == 2
        for call in mock_run_node.call_args_list:
            assert call.kwargs.get("on_progress") is callback

    def test_on_progress_defaults_to_none(
        self,
        config: Config,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
    ) -> None:
        """search() passes None for on_progress when not provided."""
        with patch("xape.tree.search.run_node") as mock_run_node:
            mock_run_node.return_value = make_node_result("node_0", "Root", 0.80)

            search(
                initial_system_prompt="Root",
                train_records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                config=config,
                run_id="test_run",
                runs_dir="/tmp/test_runs",
            )

        call_kwargs = mock_run_node.call_args.kwargs
        assert call_kwargs.get("on_progress") is None
