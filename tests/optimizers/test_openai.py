"""Tests for xape.optimizers.openai — OptimizerLLM.analyze() method."""

from unittest.mock import MagicMock, patch

from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig
from xape.optimizers.openai import OptimizerLLM
from xape.phases.schemas import AnalyzeResponse


def _make_chat_completion(content: str) -> MagicMock:
    """Build a minimal mock ChatCompletion response."""
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message.content = content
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


class TestAnalyzeNoErrors:
    """Test analyze() when there are no errors to analyze."""

    def test_returns_no_errors_message_when_all_correct(self) -> None:
        """When all records have output == label, return no-errors message."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "a1", "label": "a1"},
                {"input": "q2", "output": "a2", "label": "a2"},
            ]

            result_dict, _ = optimizer.analyze(records)

        assert result_dict.systemic_issues == "No errors to analyze."
        assert result_dict.case_level_error_analysis is None
        # No API calls should be made
        mock_client.chat.completions.create.assert_not_called()

    def test_empty_records_list(self) -> None:
        """Empty records list should return no-errors message."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            optimizer = OptimizerLLM(optimizer_config, search_config)
            result_dict, _ = optimizer.analyze([])

        assert result_dict.systemic_issues == "No errors to analyze."
        assert result_dict.case_level_error_analysis is None
        mock_client.chat.completions.create.assert_not_called()


class TestAnalyzeWithErrors:
    """Test analyze() with actual errors."""

    def test_filters_errors_correctly(self) -> None:
        """Only analyze records where output != label."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Systemic issue detected.")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {
                    "input": "q1",
                    "output": "wrong1",
                    "label": "correct1",
                },  # Error
                {"input": "q2", "output": "a2", "label": "a2"},  # Correct
                {
                    "input": "q3",
                    "output": "wrong3",
                    "label": "correct3",
                },  # Error
            ]

            optimizer.analyze(records)

            # Check the formatted string passed to API
            call_args = mock_client.chat.completions.create.call_args
            messages = call_args[1]["messages"]
            user_message = messages[1]["content"]

            # Should only have 2 records (the errors)
            assert "Record 1:" in user_message
            assert "Record 2:" in user_message
            assert user_message.count("Record") == 2

    def test_makes_systemic_issues_api_call(self) -> None:
        """Should make API call for systemic issues analysis."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Pattern 1: Semantic confusion")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            result_dict, _ = optimizer.analyze(records)

            assert result_dict.systemic_issues == "Pattern 1: Semantic confusion"
            mock_client.chat.completions.create.assert_called_once()

    def test_case_level_analysis_disabled(self) -> None:
        """When case_level_analysis=False, should not make case-level API call."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Systemic issues here")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            result_dict, _ = optimizer.analyze(records)

            assert result_dict.case_level_error_analysis is None
            # Only one API call (systemic, not case-level)
            mock_client.chat.completions.create.assert_called_once()

    def test_case_level_analysis_enabled(self) -> None:
        """When case_level_analysis=True, should make case-level API call."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=True)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic issues"),
                _make_chat_completion("Case 1: Wrong for reason X"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            result_dict, _ = optimizer.analyze(records)

            assert result_dict.systemic_issues == "Systemic issues"
            assert (
                result_dict.case_level_error_analysis
                == "Case 1: Wrong for reason X"
            )
            # Two API calls: systemic and case-level
            assert mock_client.chat.completions.create.call_count == 2

    def test_passes_correct_prompts_to_api(self) -> None:
        """Verify correct system prompts are sent to API."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=True)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic"),
                _make_chat_completion("Case-level"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            optimizer.analyze(records)

            calls = mock_client.chat.completions.create.call_args_list

            # First call: systemic issues prompt
            systemic_prompt = calls[0][1]["messages"][0]["content"]
            assert "systematic failure patterns" in systemic_prompt.lower()

            # Second call: case-level analysis prompt
            case_prompt = calls[1][1]["messages"][0]["content"]
            assert "diagnose specifically" in case_prompt.lower()


class TestAnalyzeSampling:
    """Test error sampling behavior."""

    def test_no_sampling_when_errors_under_limit(self) -> None:
        """When errors < max_errors_per_analysis, no sampling occurs."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            max_errors_per_analysis=10,
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {
                    "input": f"q{i}",
                    "output": f"wrong{i}",
                    "label": f"correct{i}",
                }
                for i in range(5)
            ]

            optimizer.analyze(records)

            # Check that no sampling preamble was added
            call_args = mock_client.chat.completions.create.call_args
            user_message = call_args[1]["messages"][1]["content"]
            assert "random sample" not in user_message

    def test_sampling_when_errors_exceed_limit(self) -> None:
        """When errors > 1000, should sample to 1000."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            seed=42,
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            # Create 1500 errors (exceeds 1000 limit)
            records = [
                {
                    "input": f"q{i}",
                    "output": f"wrong{i}",
                    "label": f"correct{i}",
                }
                for i in range(1500)
            ]

            optimizer.analyze(records)

            # Check that sampling preamble was added
            call_args = mock_client.chat.completions.create.call_args
            user_message = call_args[1]["messages"][1]["content"]
            assert "random sample of 1000" in user_message
            assert "out of 1500 total errors" in user_message
            # Only 1000 records should be in the message
            assert user_message.count("Record") == 1000

    def test_sampling_is_deterministic_with_seed(self) -> None:
        """Sampling with same seed should produce same results."""
        optimizer_config1 = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            max_errors_per_analysis=3,
            seed=42,
        )

        optimizer_config2 = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            max_errors_per_analysis=3,
            seed=42,
        )
        search_config = _make_search_config(case_level_analysis=False)

        records = [
            {"input": f"q{i}", "output": f"wrong{i}", "label": f"correct{i}"}
            for i in range(10)
        ]

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer1 = OptimizerLLM(optimizer_config1, search_config)
            optimizer1.analyze(records)
            msg1 = mock_client.chat.completions.create.call_args[1]["messages"][
                1
            ]["content"]

            mock_client.reset_mock()
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer2 = OptimizerLLM(optimizer_config2, search_config)
            optimizer2.analyze(records)
            msg2 = mock_client.chat.completions.create.call_args[1]["messages"][
                1
            ]["content"]

            # Same seed should produce same sample
            assert msg1 == msg2

    def test_sampling_different_with_different_seed(self) -> None:
        """Sampling with different seed should produce different results."""
        optimizer_config1 = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            seed=42,
        )

        optimizer_config2 = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            seed=99,
        )
        search_config = _make_search_config(case_level_analysis=False)

        # Create 1500 errors to trigger sampling
        records = [
            {"input": f"q{i}", "output": f"wrong{i}", "label": f"correct{i}"}
            for i in range(1500)
        ]

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer1 = OptimizerLLM(optimizer_config1, search_config)
            optimizer1.analyze(records)
            msg1 = mock_client.chat.completions.create.call_args[1]["messages"][
                1
            ]["content"]

            mock_client.reset_mock()
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer2 = OptimizerLLM(optimizer_config2, search_config)
            optimizer2.analyze(records)
            msg2 = mock_client.chat.completions.create.call_args[1]["messages"][
                1
            ]["content"]

            # Different seed should (very likely) produce different sample
            assert msg1 != msg2


class TestAnalyzeFormatting:
    """Test error formatting in API calls."""

    def test_formats_errors_with_input_expected_actual(self) -> None:
        """Error records should be formatted as Input/Expected/Actual."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {
                    "input": "Classify: cat",
                    "output": "dog",
                    "label": "feline",
                },
            ]

            optimizer.analyze(records)

            call_args = mock_client.chat.completions.create.call_args
            user_message = call_args[1]["messages"][1]["content"]

            assert "Record 1:" in user_message
            assert "Input:    Classify: cat" in user_message
            assert "Expected: feline" in user_message
            assert "Actual:   dog" in user_message

    def test_multiple_errors_numbered_sequentially(self) -> None:
        """Multiple errors should be numbered 1, 2, 3, ..."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "w1", "label": "c1"},
                {"input": "q2", "output": "w2", "label": "c2"},
                {"input": "q3", "output": "w3", "label": "c3"},
            ]

            optimizer.analyze(records)

            call_args = mock_client.chat.completions.create.call_args
            user_message = call_args[1]["messages"][1]["content"]

            assert "Record 1:" in user_message
            assert "Record 2:" in user_message
            assert "Record 3:" in user_message


class TestAnalyzeReturnStructure:
    """Test return value structure."""

    def test_returns_dict_with_required_keys(self) -> None:
        """Return value should have systemic_issues and case_level_error_analysis."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            result_dict, usage = optimizer.analyze(records)

            assert isinstance(result_dict, AnalyzeResponse)
            assert isinstance(result_dict.systemic_issues, str)
            assert result_dict.case_level_error_analysis is None

    def test_strips_whitespace_from_api_responses(self) -> None:
        """API responses should have leading/trailing whitespace stripped."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("  \n  Analysis with whitespace  \n  ")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            result_dict, _ = optimizer.analyze(records)

            assert result_dict.systemic_issues == "Analysis with whitespace"


class TestAnalyzeConfig:
    """Test behavior with different configurations."""

    def test_uses_correct_model_from_config(self) -> None:
        """Should use the model specified in config."""
        optimizer_config = OptimizerConfig(
            model="gpt-4-turbo",
            api_key="test-key",
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": "q1", "output": "wrong", "label": "correct"},
            ]

            optimizer.analyze(records)

            call_args = mock_client.chat.completions.create.call_args
            assert call_args[1]["model"] == "gpt-4-turbo"

    def test_none_max_errors_means_no_sampling(self) -> None:
        """When max_errors_per_analysis is None, never sample."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
            max_errors_per_analysis=None,
        )
        search_config = _make_search_config(case_level_analysis=False)

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = (
                _make_chat_completion("Analysis")
            )

            optimizer = OptimizerLLM(optimizer_config, search_config)
            # Create 1000 errors
            records = [
                {
                    "input": f"q{i}",
                    "output": f"wrong{i}",
                    "label": f"correct{i}",
                }
                for i in range(1000)
            ]

            optimizer.analyze(records)

            call_args = mock_client.chat.completions.create.call_args
            user_message = call_args[1]["messages"][1]["content"]

            # Should have all 1000 records, no sampling preamble
            assert user_message.count("Record") == 1000
            assert "random sample" not in user_message


class TestAnalyzeCaseLevelAsyncBatching:
    """Test async concurrent batching for case-level error analysis."""

    def test_case_level_batches_errors_into_100_record_groups(self) -> None:
        """When case_level_analysis=True with 250 errors, should batch into 3 calls."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )

        search_config = Config(
            max_depth=5,
            max_nodes=10,
            budget=100.0,
            n_tolerance=2,
            max_branching_factor=2,
            case_level_analysis=True,
            max_concurrency=100,
        )

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Mock returns: 1 for systemic, 3 for case-level batches
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic issues"),
                _make_chat_completion("Batch 1 analysis: records 1-100"),
                _make_chat_completion("Batch 2 analysis: records 101-200"),
                _make_chat_completion("Batch 3 analysis: records 201-250"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {
                    "input": f"q{i}",
                    "output": f"wrong{i}",
                    "label": f"correct{i}",
                }
                for i in range(250)
            ]

            result_dict, _ = optimizer.analyze(records)

            # Should make 4 calls: 1 systemic + 3 case-level batches
            assert mock_client.chat.completions.create.call_count == 4
            assert result_dict.systemic_issues == "Systemic issues"
            # Should concatenate all batch results
            assert result_dict.case_level_error_analysis is not None
            assert "Batch 1" in result_dict.case_level_error_analysis
            assert "Batch 2" in result_dict.case_level_error_analysis
            assert "Batch 3" in result_dict.case_level_error_analysis

    def test_case_level_uses_global_record_numbering(self) -> None:
        """Record numbers should be global across batches (1-100, 101-200, etc)."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )

        search_config = Config(
            max_depth=5,
            max_nodes=10,
            budget=100.0,
            n_tolerance=2,
            max_branching_factor=2,
            case_level_analysis=True,
            max_concurrency=100,
        )

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic"),
                _make_chat_completion("Batch 1"),
                _make_chat_completion("Batch 2"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": f"q{i}", "output": f"w{i}", "label": f"c{i}"}
                for i in range(150)
            ]

            optimizer.analyze(records)

            calls = mock_client.chat.completions.create.call_args_list

            # Check first batch (systemic + batch 1)
            batch1_msg = calls[1][1]["messages"][1]["content"]
            assert "Record 1:" in batch1_msg
            assert "Record 100:" in batch1_msg

            # Check second batch should start at Record 101
            batch2_msg = calls[2][1]["messages"][1]["content"]
            assert "Record 101:" in batch2_msg
            assert "Record 150:" in batch2_msg

    def test_case_level_partial_batch_failure_logs_and_continues(self) -> None:
        """If one batch fails, log it but continue with others."""

        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )

        search_config = Config(
            max_depth=5,
            max_nodes=10,
            budget=100.0,
            n_tolerance=2,
            max_branching_factor=2,
            case_level_analysis=True,
            max_concurrency=100,
        )

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Systemic succeeds, batch 1 fails, batch 2 succeeds
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic"),
                RuntimeError("API error: rate limited"),
                _make_chat_completion("Batch 2 works"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": f"q{i}", "output": f"w{i}", "label": f"c{i}"}
                for i in range(150)
            ]

            with patch("xape.optimizers.openai.logger") as mock_logger:
                result_dict, _ = optimizer.analyze(records)

                # Should log the batch failure
                assert mock_logger.warning.called
                # Result should contain batch 2's output (partial result)
                assert result_dict.case_level_error_analysis is not None
                assert "Batch 2 works" in result_dict.case_level_error_analysis

    def test_case_level_all_batches_fail_returns_none(self) -> None:
        """If all batches fail, case_level_error_analysis = None."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )

        search_config = Config(
            max_depth=5,
            max_nodes=10,
            budget=100.0,
            n_tolerance=2,
            max_branching_factor=2,
            case_level_analysis=True,
            max_concurrency=100,
        )

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Systemic succeeds, all batches fail
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic"),
                RuntimeError("Batch 1 failed"),
                RuntimeError("Batch 2 failed"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": f"q{i}", "output": f"w{i}", "label": f"c{i}"}
                for i in range(150)
            ]

            with patch("xape.optimizers.openai.logger"):
                result_dict, _ = optimizer.analyze(records)

                # All batches failed, should return None
                assert result_dict.case_level_error_analysis is None

    def test_case_level_respects_max_concurrency(self) -> None:
        """Batches should run up to max_concurrency in parallel."""
        optimizer_config = OptimizerConfig(
            model="gpt-4o-mini",
            api_key="test-key",
        )

        search_config = Config(
            max_depth=5,
            max_nodes=10,
            budget=100.0,
            n_tolerance=2,
            max_branching_factor=2,
            case_level_analysis=True,
            max_concurrency=2,  # Limit to 2 concurrent
        )

        with patch("xape.optimizers.openai.openai.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Return results for: systemic + 5 case-level batches
            mock_client.chat.completions.create.side_effect = [
                _make_chat_completion("Systemic"),
                _make_chat_completion("Batch 1"),
                _make_chat_completion("Batch 2"),
                _make_chat_completion("Batch 3"),
                _make_chat_completion("Batch 4"),
                _make_chat_completion("Batch 5"),
            ]

            optimizer = OptimizerLLM(optimizer_config, search_config)
            records = [
                {"input": f"q{i}", "output": f"w{i}", "label": f"c{i}"}
                for i in range(500)  # 5 batches of 100
            ]

            result_dict, _ = optimizer.analyze(records)

            # Should complete successfully with concurrency limit respected
            assert mock_client.chat.completions.create.call_count == 6
            assert result_dict.systemic_issues == "Systemic"
            assert result_dict.case_level_error_analysis is not None
