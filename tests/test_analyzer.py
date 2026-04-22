"""Tests for Phase 3: error analysis via the optimizer LLM."""

from unittest.mock import MagicMock

import pytest

from xape.config.optimizer import OptimizerConfig
from xape.optimizers.openai import OptimizerUsage
from xape.phases.analyzer import analyze
from xape.phases.schemas import AnalyzeResponse


@pytest.fixture
def optimizer_config() -> OptimizerConfig:
    """A mock optimizer config."""
    return OptimizerConfig(
        model="gpt-4o",
        api_key="test-key",
        base_url=None,
    )


def _analysis_return(
    systemic_issues: str, case_level: str | None = None
) -> tuple[AnalyzeResponse, OptimizerUsage]:
    return (
        AnalyzeResponse(systemic_issues=systemic_issues, case_level_error_analysis=case_level),
        OptimizerUsage(input_tokens=0, output_tokens=0),
    )


@pytest.fixture
def mock_optimizer() -> MagicMock:
    """A mock optimizer LLM that returns structured analysis."""
    optimizer = MagicMock()
    optimizer.analyze = MagicMock(
        return_value=_analysis_return(
            systemic_issues="Model confuses person names with place names.",
            case_level=(
                "Case 1: Expected 'John' (person), got 'Boston' (place). "
                "Case 2: Expected 'Paris' (place), got 'Alice' (person)."
            ),
        )
    )
    return optimizer


class TestAnalyzeBasic:
    """Test basic analyzer functionality."""

    def test_analyze_returns_systemic_issues(self, mock_optimizer: MagicMock) -> None:
        """Analyzer returns non-empty systemic_issues string."""
        records = [
            {"input": "Is John a place?", "output": "Boston", "label": "person"},
            {"input": "Is Paris a person?", "output": "Alice", "label": "place"},
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        assert result.systemic_issues
        assert isinstance(result.systemic_issues, str)
        assert len(result.systemic_issues) > 0

    def test_analyze_returns_case_level_analysis_when_enabled(
        self, mock_optimizer: MagicMock
    ) -> None:
        """Analyzer returns case_level_error_analysis when optimizer has it enabled."""
        records = [
            {"input": "Is John a place?", "output": "Boston", "label": "person"},
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        assert result.case_level_error_analysis is not None
        assert isinstance(result.case_level_error_analysis, str)

    def test_analyze_returns_none_case_level_analysis_when_disabled(
        self, mock_optimizer: MagicMock
    ) -> None:
        """Analyzer returns None for case_level_error_analysis when optimizer disables it."""
        mock_optimizer.analyze.return_value = _analysis_return(
            systemic_issues="Some issues", case_level=None
        )
        records = [
            {"input": "Is John a place?", "output": "Boston", "label": "person"},
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        assert result.case_level_error_analysis is None

    def test_analyze_output_structure(self, mock_optimizer: MagicMock) -> None:
        """Analyzer returns dict with systemic_issues and case_level_error_analysis keys."""
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        assert isinstance(result, AnalyzeResponse)
        assert hasattr(result, "systemic_issues")
        assert hasattr(result, "case_level_error_analysis")

    def test_analyze_calls_optimizer_with_records(self, mock_optimizer: MagicMock) -> None:
        """Analyzer calls the optimizer.analyze with the records."""
        records = [
            {"input": "q1", "output": "out1", "label": "l1"},
            {"input": "q2", "output": "out2", "label": "l2"},
        ]

        analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        mock_optimizer.analyze.assert_called_once()
        # Check that records were passed
        call_args = mock_optimizer.analyze.call_args
        assert call_args[1]["records"] == records

    def test_analyze_calls_optimizer_analyze_method(
        self, mock_optimizer: MagicMock
    ) -> None:
        """Analyzer calls the optimizer's analyze method."""
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        mock_optimizer.analyze.assert_called_once_with(
            records=records, error_detector=None
        )

    def test_analyze_with_empty_records(self, mock_optimizer: MagicMock) -> None:
        """Analyzer handles empty records list (delegates to optimizer)."""
        mock_optimizer.analyze.return_value = _analysis_return(
            systemic_issues="No records provided.", case_level=None
        )

        result, _ = analyze(
            records=[],
            optimizer=mock_optimizer,
        )

        assert result.systemic_issues
        mock_optimizer.analyze.assert_called_once()

    def test_analyze_with_multiple_records(self, mock_optimizer: MagicMock) -> None:
        """Analyzer processes multiple records correctly."""
        records = [
            {"input": f"input_{i}", "output": f"output_{i}", "label": f"label_{i}"}
            for i in range(5)
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        assert result.systemic_issues
        call_args = mock_optimizer.analyze.call_args
        assert len(call_args[1]["records"]) == 5


class TestAnalyzeOptimizer:
    """Test interaction with the optimizer LLM."""

    def test_analyze_requires_optimizer(self) -> None:
        """Analyzer requires an optimizer to be passed."""
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        with pytest.raises(TypeError):
            # Missing optimizer argument
            analyze(  # type: ignore[call-arg]
                records=records,
            )

    def test_analyze_propagates_optimizer_errors(
        self, mock_optimizer: MagicMock
    ) -> None:
        """Analyzer wraps and re-raises errors from the optimizer LLM."""
        from xape.phases.analyzer import AnalyzerError

        mock_optimizer.analyze.side_effect = ValueError("API error: rate limited")
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        with pytest.raises(AnalyzerError, match="Optimizer failed"):
            analyze(
                records=records,
                optimizer=mock_optimizer,
            )


class TestAnalyzeRecordFormat:
    """Test that analyzer expects correct record format."""

    def test_analyze_expects_input_output_label_keys(
        self, mock_optimizer: MagicMock
    ) -> None:
        """Analyzer expects records with 'input', 'output', 'label' keys."""
        # This test documents the contract; actual validation may be in optimizer
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        result, _ = analyze(
            records=records,
            optimizer=mock_optimizer,
        )

        # Should succeed
        assert result is not None


class TestAnalyzeErrorDetector:
    """Test error_detector parameter."""

    def test_error_detector_passed_to_optimizer(
        self, mock_optimizer: MagicMock
    ) -> None:
        """error_detector is passed to optimizer.analyze()."""
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        def custom_error_detector(output: str, label: str) -> bool:
            return output != label

        analyze(
            records=records,
            optimizer=mock_optimizer,
            error_detector=custom_error_detector,
        )

        # Verify error_detector was passed to optimizer
        mock_optimizer.analyze.assert_called_once()
        call_kwargs = mock_optimizer.analyze.call_args[1]
        assert "error_detector" in call_kwargs
        assert call_kwargs["error_detector"] == custom_error_detector

    def test_none_error_detector_passed_to_optimizer(
        self, mock_optimizer: MagicMock
    ) -> None:
        """None error_detector is passed to optimizer."""
        records = [
            {"input": "test", "output": "result", "label": "label"},
        ]

        analyze(
            records=records,
            optimizer=mock_optimizer,
            error_detector=None,
        )

        # Verify error_detector=None was passed to optimizer
        mock_optimizer.analyze.assert_called_once()
        call_kwargs = mock_optimizer.analyze.call_args[1]
        assert "error_detector" in call_kwargs
        assert call_kwargs["error_detector"] is None
