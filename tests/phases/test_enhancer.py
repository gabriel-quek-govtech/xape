"""Tests for xape.phases.enhancer — Phase 4 prompt enhancement.

US-012 acceptance criteria:
  - Returns `explanations: str` and `updated_system_prompts: list[str]`
  - `explanations` contains prose rationale for all candidate strategies (concatenated)
  - Each prompt in `updated_system_prompts` is a complete, standalone system prompt
  - `len(updated_system_prompts)` ≤ `max_branching_factor`
  - May return an empty list (no improvement found); this is not treated as an error
"""

from unittest.mock import MagicMock, patch

import pytest

from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig
from xape.optimizers.openai import (
    OptimizerUsage,
    _PromptStrategies,
    _PromptStrategy,
)
from xape.phases.enhancer import EnhancerError, enhance
from xape.phases.schemas import EnhanceResponse


def _make_parse_response(strategies: list[dict[str, str]]) -> MagicMock:
    """Build a minimal mock parse() response with structured output."""
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message.refusal = None
    mock.choices[0].message.parsed = _PromptStrategies(
        strategies=[_PromptStrategy(**s) for s in strategies]
    )
    return mock


def _make_search_config(
    case_level_analysis: bool = False, max_branching_factor: int = 2
) -> Config:
    """Build a test Config."""
    return Config(
        max_depth=5,
        max_nodes=10,
        budget=10.0,
        n_tolerance=2,
        max_branching_factor=max_branching_factor,
        case_level_analysis=case_level_analysis,
    )


class TestEnhance:
    """Test enhance() Phase 4 callable."""

    def test_returns_explanations_and_updated_prompts(self) -> None:
        """enhance() returns EnhanceResponse with explanations and updated_system_prompts."""
        optimizer = MagicMock()
        optimizer.enhance.return_value = (
            EnhanceResponse(
                explanations="Strategy 1: add clarity\n\nStrategy 2: be more concise",
                updated_system_prompts=["Be clear. You are helpful.", "Be concise."],
            ),
            OptimizerUsage(input_tokens=0, output_tokens=0),
        )

        result, _ = enhance(
            system_prompt="You are helpful.",
            systemic_issues="Too verbose.",
            case_level_error_analysis=None,
            optimizer=optimizer,
        )

        assert isinstance(result, EnhanceResponse)
        assert isinstance(result.explanations, str)
        assert isinstance(result.updated_system_prompts, list)

    def test_empty_strategies_returns_empty_list(self) -> None:
        """When LLM returns empty array, updated_system_prompts is empty list."""
        optimizer = MagicMock()
        optimizer.enhance.return_value = (
            EnhanceResponse(explanations="", updated_system_prompts=[]),
            OptimizerUsage(input_tokens=0, output_tokens=0),
        )

        result, _ = enhance(
            system_prompt="You are helpful.",
            systemic_issues="Too verbose.",
            case_level_error_analysis=None,
            optimizer=optimizer,
        )

        assert result.updated_system_prompts == []
        assert result.explanations == ""

    def test_respects_max_branching_factor(self) -> None:
        """updated_system_prompts length <= max_branching_factor."""
        optimizer = MagicMock()
        optimizer.enhance.return_value = (
            EnhanceResponse(explanations="S1\n\nS2", updated_system_prompts=["P1", "P2"]),
            OptimizerUsage(input_tokens=0, output_tokens=0),
        )

        result, _ = enhance(
            system_prompt="Original",
            systemic_issues="Issues",
            case_level_error_analysis=None,
            optimizer=optimizer,
        )

        assert len(result.updated_system_prompts) <= 2

    def test_passes_all_inputs_to_optimizer(self) -> None:
        """enhance() passes system_prompt, systemic_issues, case_level_error_analysis to optimizer."""
        optimizer = MagicMock()
        optimizer.enhance.return_value = (
            EnhanceResponse(explanations="Test", updated_system_prompts=[]),
            OptimizerUsage(input_tokens=0, output_tokens=0),
        )

        enhance(
            system_prompt="Original prompt",
            systemic_issues="Systemic issues text",
            case_level_error_analysis="Case level text",
            optimizer=optimizer,
        )

        optimizer.enhance.assert_called_once_with(
            system_prompt="Original prompt",
            systemic_issues="Systemic issues text",
            case_level_error_analysis="Case level text",
        )

    def test_handles_case_level_analysis_none(self) -> None:
        """Case level analysis can be None."""
        optimizer = MagicMock()
        optimizer.enhance.return_value = (
            EnhanceResponse(explanations="Test", updated_system_prompts=["Improved"]),
            OptimizerUsage(input_tokens=0, output_tokens=0),
        )

        result, _ = enhance(
            system_prompt="Original",
            systemic_issues="Issues",
            case_level_error_analysis=None,
            optimizer=optimizer,
        )

        assert result.updated_system_prompts == ["Improved"]


class TestOptimizerEnhance:
    """Test OptimizerLLM.enhance() method."""

    def test_returns_parsed_json_structure(self) -> None:
        """enhance() parses LLM JSON response into explanations and prompts."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(max_branching_factor=2)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([
                    {"explanation": "Add detail", "updated_system_prompt": "Be detailed."},
                    {"explanation": "Be concise", "updated_system_prompt": "Be brief."},
                ])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            result_dict, _ = optimizer.enhance(
                system_prompt="Original",
                systemic_issues="Too vague",
                case_level_error_analysis=None,
            )

        assert result_dict.explanations == "Add detail\n\nBe concise"
        assert result_dict.updated_system_prompts == ["Be detailed.", "Be brief."]

    def test_empty_array_response(self) -> None:
        """When LLM returns [], result has empty list and empty string."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config()

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            result_dict, _ = optimizer.enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
            )

        assert result_dict.explanations == ""
        assert result_dict.updated_system_prompts == []

    def test_prompt_includes_case_level_when_provided(self) -> None:
        """When case_level_error_analysis is provided, it's included in the LLM prompt."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=True)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            optimizer.enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis="Detailed errors",
            )

            call_args = mock_client.beta.chat.completions.parse.call_args
            messages = call_args[1]["messages"]
            user_message = messages[0]["content"]

            assert "Detailed errors" in user_message

    def test_prompt_excludes_case_level_when_none(self) -> None:
        """When case_level_error_analysis is None, it's not included in the LLM prompt."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config()

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            optimizer.enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
            )

            call_args = mock_client.beta.chat.completions.parse.call_args
            messages = call_args[1]["messages"]
            user_message = messages[0]["content"]

            assert "CASE-LEVEL" not in user_message

    def test_system_prompt_included_in_llm_call(self) -> None:
        """System prompt and systemic issues are included in the LLM call."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config()

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            optimizer.enhance(
                system_prompt="Original prompt text",
                systemic_issues="Identified issues",
                case_level_error_analysis=None,
            )

            call_args = mock_client.beta.chat.completions.parse.call_args
            messages = call_args[1]["messages"]
            user_message = messages[0]["content"]

            assert "Original prompt text" in user_message
            assert "Identified issues" in user_message

    def test_max_branching_factor_in_prompt(self) -> None:
        """max_branching_factor is formatted into the prompt."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(max_branching_factor=5)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            optimizer.enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
            )

            call_args = mock_client.beta.chat.completions.parse.call_args
            messages = call_args[1]["messages"]
            user_message = messages[0]["content"]

            assert "5" in user_message

    def test_system_prompt_with_placeholders_no_keyerror(self) -> None:
        """system_prompt containing {placeholder} markers does not raise KeyError."""
        from xape.optimizers.openai import OptimizerLLM

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config()

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.beta.chat.completions.parse.return_value = (
                _make_parse_response([])
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            result, _ = optimizer.enhance(
                system_prompt="You process {input} and return {output}.",
                systemic_issues="Issues",
                case_level_error_analysis=None,
            )

        assert result.updated_system_prompts == []
        call_args = mock_client.beta.chat.completions.parse.call_args
        user_message = call_args[1]["messages"][0]["content"]
        assert "{input}" in user_message
        assert "{output}" in user_message

class TestEnhancerError:
    """Test that enhance() wraps optimizer failures as EnhancerError."""

    def test_raises_enhancer_error_on_value_error(self) -> None:
        """enhance() re-raises ValueError from optimizer as EnhancerError."""
        optimizer = MagicMock()
        optimizer.enhance.side_effect = ValueError("invalid JSON response")

        with pytest.raises(EnhancerError) as exc_info:
            enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
                optimizer=optimizer,
            )

        assert "ValueError" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, ValueError)

    def test_raises_enhancer_error_on_runtime_error(self) -> None:
        """enhance() re-raises arbitrary exceptions from optimizer as EnhancerError."""
        optimizer = MagicMock()
        optimizer.enhance.side_effect = RuntimeError("connection failed")

        with pytest.raises(EnhancerError) as exc_info:
            enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
                optimizer=optimizer,
            )

        assert "RuntimeError" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_enhancer_error_chained_from_original(self) -> None:
        """EnhancerError preserves the original exception as __cause__."""
        original = ValueError("parse failed")
        optimizer = MagicMock()
        optimizer.enhance.side_effect = original

        with pytest.raises(EnhancerError) as exc_info:
            enhance(
                system_prompt="Original",
                systemic_issues="Issues",
                case_level_error_analysis=None,
                optimizer=optimizer,
            )

        assert exc_info.value.__cause__ is original
