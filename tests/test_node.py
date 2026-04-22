"""Tests for tree node orchestration (Phase 1-4 coordination)."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from xape.adapters.base import AdapterUsage
from xape.config.optimizer import OptimizerConfig
from xape.optimizers.openai import OptimizerUsage
from xape.phases.schemas import AnalyzeResponse, EnhanceResponse
from xape.storage.schema import NodeResult
from xape.tree.node import run_node


@pytest.fixture
def records() -> list[dict[str, str]]:
    """Test records with input, output, label."""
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
        AdapterUsage(input_tokens=100, output_tokens=50),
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
    optimizer.optimizer_config = OptimizerConfig(model="gpt-4o-mini", api_key="test-key")
    optimizer.analyze.return_value = (
        AnalyzeResponse(
            systemic_issues="Some issues found.",
            case_level_error_analysis="Case-by-case analysis here.",
        ),
        OptimizerUsage(input_tokens=200, output_tokens=100),
    )
    optimizer.enhance.return_value = (
        EnhanceResponse(
            explanations="Strategy 1: improve clarity.",
            updated_system_prompts=["Improved prompt 1"],
        ),
        OptimizerUsage(input_tokens=150, output_tokens=75),
    )
    return optimizer


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """Temporary runs directory, auto-cleaned after each test."""
    return tmp_path


@pytest.fixture
def run_id() -> str:
    return "test_run"


class TestNodeOrchestration:
    """Test node orchestration and phase coordination."""

    def test_node_returns_node_result(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node returns a NodeResult object."""
        result = run_node(
            system_prompt="You are a helpful assistant.",
            records=records,
            metric=mock_metric,
            adapter=mock_adapter,
            optimizer=mock_optimizer,
            node_id="node_0",
            parent_id=None,
            depth=0,
            run_id=run_id,
            runs_dir=runs_dir,
        )

        assert isinstance(result, NodeResult)

    def test_node_result_has_all_fields(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """NodeResult contains all required fields."""
        result = run_node(
            system_prompt="You are a helpful assistant.",
            records=records,
            metric=mock_metric,
            adapter=mock_adapter,
            optimizer=mock_optimizer,
            node_id="node_0",
            parent_id=None,
            depth=0,
            run_id=run_id,
            runs_dir=runs_dir,
        )

        assert result.node_id == "node_0"
        assert result.parent_id is None
        assert result.depth == 0
        assert result.system_prompt == "You are a helpful assistant."
        assert isinstance(result.performance, float)
        assert isinstance(result.systemic_issues, str)
        assert isinstance(result.case_level_error_analysis, (str, type(None)))
        assert isinstance(result.explanations, str)
        assert isinstance(result.updated_system_prompts, list)
        assert isinstance(result.cost_usd, float)
        assert isinstance(result.timestamp, datetime)

    def test_node_calls_all_phases_in_order(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node calls Phase 1, 2, 3, 4 in sequence."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["output1", "output2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.85
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis="Analysis"),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="Explanations", updated_system_prompts=["Prompt 1"]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            mock_phase1.assert_called_once()
            mock_phase2.assert_called_once()
            mock_phase3.assert_called_once()
            mock_phase4.assert_called_once()

    def test_node_captures_performance_from_phase2(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node captures performance score from Phase 2."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.92
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="Ex", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            assert result.performance == 0.92

    def test_node_captures_error_analysis_from_phase3(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node captures systemic_issues and case_level_error_analysis from Phase 3."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.75
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Model confuses X and Y.", case_level_error_analysis="Case 1: confused X. Case 2: confused Y."),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="Ex", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            assert result.systemic_issues == "Model confuses X and Y."
            assert result.case_level_error_analysis == "Case 1: confused X. Case 2: confused Y."

    def test_node_captures_enhancements_from_phase4(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node captures explanations and updated_system_prompts from Phase 4."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.80
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="Strategy: improve clarity.", updated_system_prompts=["Improved prompt A", "Improved prompt B"]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            assert result.explanations == "Strategy: improve clarity."
            assert result.updated_system_prompts == ["Improved prompt A", "Improved prompt B"]

    def test_node_handles_empty_updated_system_prompts(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node handles empty updated_system_prompts (leaf node) gracefully."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.50
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="No improvements found.", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            # Should complete without error
            assert result.updated_system_prompts == []

    def test_node_preserves_metadata(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node preserves node_id, parent_id, depth, and system_prompt in result."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="E", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Test prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_3",
                parent_id="node_1",
                depth=2,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            assert result.node_id == "node_3"
            assert result.parent_id == "node_1"
            assert result.depth == 2
            assert result.system_prompt == "Test prompt"

    def test_node_sets_timestamp(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node sets timestamp to current time."""
        before = datetime.now()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="E", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

        after = datetime.now()

        assert before <= result.timestamp <= after


class TestNodeCostTracking:
    """Test node cost tracking and budget enforcement."""

    def test_node_initializes_cost_tracker_without_budget(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node initializes CostTracker with no arguments; budget enforcement is the search-level tracker's responsibility."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.CostTracker") as mock_tracker_class:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="E", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            mock_tracker_instance = MagicMock()
            mock_tracker_instance.total_cost_usd = 0.05
            mock_tracker_class.return_value = mock_tracker_instance

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            mock_tracker_class.assert_called_once_with()

    def test_node_captures_cost_from_tracker(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node captures total_cost_usd from CostTracker."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.CostTracker") as mock_tracker_class:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="E", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            mock_tracker_instance = MagicMock()
            mock_tracker_instance.total_cost_usd = 2.34
            mock_tracker_class.return_value = mock_tracker_instance

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            assert result.cost_usd == 2.34


class TestNodePersistence:
    """Test node result persistence."""

    def test_node_persists_result_to_disk(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Node persists result to disk when run_id and runs_dir provided."""
        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write") as mock_write:

            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="E", updated_system_prompts=[]),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

            # write is called twice: partial after Phase 2, final after Phase 4
            assert mock_write.call_count == 2


class TestProgressCallback:
    """Test that run_node emits progress events via on_progress callback."""

    def _make_phase_patches(self) -> tuple[object, ...]:
        from unittest.mock import patch

        return (
            patch("xape.tree.node.run"),
            patch("xape.tree.node.evaluate"),
            patch("xape.tree.node.analyze"),
            patch("xape.tree.node.enhance"),
        )

    def test_callback_called_on_node_start(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """on_progress is called with event_type='node_start' before phases run."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = ([], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.return_value = (EnhanceResponse(explanations="E", updated_system_prompts=[]), OptimizerUsage(input_tokens=0, output_tokens=0))

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=2,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        first_event = callback.call_args_list[0].args[0]
        assert first_event.event_type == "node_start"
        assert first_event.node_id == "node_0"
        assert first_event.depth == 2

    def test_callback_called_after_each_phase(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """on_progress is called once per phase_complete event (4 total after node_start)."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.return_value = (EnhanceResponse(explanations="E", updated_system_prompts=[]), OptimizerUsage(input_tokens=0, output_tokens=0))

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        event_types = [c.args[0].event_type for c in callback.call_args_list]
        phases = [c.args[0].phase for c in callback.call_args_list if c.args[0].event_type == "phase_complete"]
        assert event_types[0] == "node_start"
        assert phases == [1, 2, 3, 4]

    def test_callback_includes_score_after_phase2(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Phase 2 event includes the performance score."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = ([], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.73
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.return_value = (EnhanceResponse(explanations="E", updated_system_prompts=[]), OptimizerUsage(input_tokens=0, output_tokens=0))

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        phase2_event = next(c.args[0] for c in callback.call_args_list if c.args[0].event_type == "phase_complete" and c.args[0].phase == 2)
        assert phase2_event.score == pytest.approx(0.73)

    def test_callback_includes_n_candidates_after_phase4(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """Phase 4 event includes the number of candidate prompts generated."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.return_value = (EnhanceResponse(explanations="E", updated_system_prompts=["P1", "P2", "P3"]), OptimizerUsage(input_tokens=0, output_tokens=0))

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        phase4_event = next(c.args[0] for c in callback.call_args_list if c.args[0].event_type == "phase_complete" and c.args[0].phase == 4)
        assert phase4_event.n_candidates == 3

    def test_callback_called_on_phase3_failure(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """on_progress emits phase_failed event when Phase 3 raises."""
        from xape.adapters.base import AdapterUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = ([], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.side_effect = RuntimeError("analysis failed")

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        failed_event = next(c.args[0] for c in callback.call_args_list if c.args[0].event_type == "phase_failed")
        assert failed_event.phase == 3

    def test_callback_called_on_phase4_failure(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """on_progress emits phase_failed event when Phase 4 raises."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        callback = MagicMock()

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.side_effect = RuntimeError("enhance failed")

            run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
                on_progress=callback,
            )

        failed_event = next(c.args[0] for c in callback.call_args_list if c.args[0].event_type == "phase_failed")
        assert failed_event.phase == 4

    def test_no_error_when_callback_is_none(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        """run_node works normally when on_progress is None (default)."""
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4, \
             patch("xape.tree.node.write"):
            mock_phase1.return_value = ([], AdapterUsage(input_tokens=0, output_tokens=0))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (AnalyzeResponse(systemic_issues="I", case_level_error_analysis=None), OptimizerUsage(input_tokens=0, output_tokens=0))
            mock_phase4.return_value = (EnhanceResponse(explanations="E", updated_system_prompts=[]), OptimizerUsage(input_tokens=0, output_tokens=0))

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

        assert isinstance(result, NodeResult)


class TestPhaseDetailTracking:
    """Test that run_node populates phase_details in the returned NodeResult."""

    def _run_all_phases(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> NodeResult:
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:
            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=100, output_tokens=50))
            mock_phase2.return_value = 0.85
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=200, output_tokens=80),
            )
            mock_phase4.return_value = (
                EnhanceResponse(explanations="Better prompt.", updated_system_prompts=["Improved"]),
                OptimizerUsage(input_tokens=150, output_tokens=60),
            )
            return run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

    def test_successful_run_has_all_four_phases(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        result = self._run_all_phases(records, mock_adapter, mock_metric, mock_optimizer, runs_dir, run_id)
        assert set(result.phase_details.keys()) == {"run", "evaluate", "analyze", "enhance"}

    def test_phase_detail_fields_are_non_negative(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        result = self._run_all_phases(records, mock_adapter, mock_metric, mock_optimizer, runs_dir, run_id)
        for phase_name, detail in result.phase_details.items():
            assert detail.duration_seconds >= 0, f"{phase_name}: negative duration"
            assert detail.cost_usd >= 0, f"{phase_name}: negative cost"

    def test_evaluate_phase_has_zero_cost(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        result = self._run_all_phases(records, mock_adapter, mock_metric, mock_optimizer, runs_dir, run_id)
        assert result.phase_details["evaluate"].cost_usd == 0.0

    def test_phase3_failure_includes_only_run_and_evaluate(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        from xape.adapters.base import AdapterUsage

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3:
            mock_phase1.return_value = (["out1"], AdapterUsage(input_tokens=10, output_tokens=5))
            mock_phase2.return_value = 0.5
            mock_phase3.side_effect = RuntimeError("analyze failed")

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

        assert "run" in result.phase_details
        assert "evaluate" in result.phase_details
        assert "analyze" not in result.phase_details
        assert "enhance" not in result.phase_details

    def test_phase4_failure_includes_run_evaluate_and_analyze(
        self,
        records: list[dict[str, str]],
        mock_adapter: MagicMock,
        mock_metric: MagicMock,
        mock_optimizer: MagicMock,
        runs_dir: Path,
        run_id: str,
    ) -> None:
        from xape.adapters.base import AdapterUsage
        from xape.optimizers.openai import OptimizerUsage

        with patch("xape.tree.node.run") as mock_phase1, \
             patch("xape.tree.node.evaluate") as mock_phase2, \
             patch("xape.tree.node.analyze") as mock_phase3, \
             patch("xape.tree.node.enhance") as mock_phase4:
            mock_phase1.return_value = (["out1", "out2"], AdapterUsage(input_tokens=10, output_tokens=5))
            mock_phase2.return_value = 0.5
            mock_phase3.return_value = (
                AnalyzeResponse(systemic_issues="Issues", case_level_error_analysis=None),
                OptimizerUsage(input_tokens=100, output_tokens=40),
            )
            mock_phase4.side_effect = RuntimeError("enhance failed")

            result = run_node(
                system_prompt="Prompt",
                records=records,
                metric=mock_metric,
                adapter=mock_adapter,
                optimizer=mock_optimizer,
                node_id="node_0",
                parent_id=None,
                depth=0,
                run_id=run_id,
                runs_dir=runs_dir,
            )

        assert "run" in result.phase_details
        assert "evaluate" in result.phase_details
        assert "analyze" in result.phase_details
        assert "enhance" not in result.phase_details
