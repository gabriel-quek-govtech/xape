"""Tests for xape.adapters.openai — US-008 (TASK-010)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from xape.adapters.base import LLMAdapter
from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig


def _make_completion(content: str) -> MagicMock:
    """Build a minimal mock ChatCompletion response."""
    mock = MagicMock()
    mock.choices[0].message.content = content
    mock.usage.prompt_tokens = 10
    mock.usage.completion_tokens = 5
    return mock


def _make_config(
    max_concurrency: int = 100,
    max_records: int = 10000,
) -> Config:
    """Build a minimal Config for testing."""
    return Config(
        max_depth=5,
        max_nodes=10,
        budget=100.0,
        n_tolerance=2,
        max_branching_factor=2,
        case_level_analysis=False,
        max_concurrency=max_concurrency,
        max_records=max_records,
    )


def _make_optimizer_config(model: str = "gpt-4o-mini") -> OptimizerConfig:
    """Build a minimal OptimizerConfig for testing."""
    return OptimizerConfig(model=model, api_key="test-key")


class TestProtocol:
    def test_satisfies_llm_adapter_protocol(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
            )

        assert isinstance(adapter, LLMAdapter)


class TestCall:
    def test_returns_one_output_per_record(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    _make_completion("output_a"),
                    _make_completion("output_b"),
                ]
            )

            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
            )
            outputs, usage = adapter(
                "Be helpful", [{"input": "input_a"}, {"input": "input_b"}]
            )

        assert outputs == ["output_a", "output_b"]
        assert usage.input_tokens > 0
        assert usage.output_tokens > 0

    def test_passes_system_prompt_and_user_input_to_api(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                return_value=_make_completion("result")
            )

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            adapter("My system prompt", [{"input": "user query"}])

        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "My system prompt"},
                {"role": "user", "content": "user query"},
            ],
        )

    def test_empty_records_returns_empty_list_without_api_call(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock()

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            outputs, usage = adapter("prompt", [])

        assert outputs == []
        mock_client.chat.completions.create.assert_not_called()

    def test_preserves_output_order_across_multiple_records(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[_make_completion(f"out_{i}") for i in range(5)]
            )

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            outputs, usage = adapter("prompt", [{"input": f"in_{i}"} for i in range(5)])

        assert outputs == [f"out_{i}" for i in range(5)]

    def test_non_string_input_field_is_coerced_to_string(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                return_value=_make_completion("42")
            )

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            adapter("prompt", [{"input": 42}])

        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "prompt"},
                {"role": "user", "content": "42"},
            ],
        )

    def test_placeholder_in_template_is_substituted_from_record(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                return_value=_make_completion("ok")
            )

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            adapter(
                "What is {user}'s view on {statement}",
                [
                    {
                        "input": "Elaborate.",
                        "user": "Alice",
                        "statement": "AI safety",
                    }
                ],
            )

        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "What is Alice's view on AI safety",
                },
                {"role": "user", "content": "Elaborate."},
            ],
        )

    def test_input_placeholder_in_template_raises_value_error(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())

        import pytest

        with pytest.raises(ValueError, match="reserved"):
            adapter(
                "Summarize {input} for {user}",
                [{"input": "some text", "user": "Alice"}],
            )

    def test_missing_placeholder_key_returns_none_on_error(self) -> None:
        """Missing placeholder key should cause API call to fail, return None."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock()

            with patch("xape.adapters.openai.logger"):
                adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config()
                )
                outputs, usage = adapter(
                    "What is {user}'s view on {statement}",
                    [
                        {"input": "Elaborate.", "user": "Alice"}
                    ],  # "statement" missing
                )

                # Missing key raises exception, which is caught and returns None
                assert outputs == [None]

    def test_api_key_forwarded_to_openai_client(self) -> None:
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            custom_config = OptimizerConfig(model="gpt-4o-mini", api_key="sk-test")
            DefaultAdapter(
                optimizer_config=custom_config,
                config=_make_config()
            )

        mock_cls.assert_called_once_with(api_key="sk-test", base_url=None)


class TestConcurrency:
    """Test concurrency limits via semaphore."""

    def test_max_concurrency_limits_inflight_requests(self) -> None:
        """With max_concurrency=2 and 10 records, verify peak inflight ≤ 2."""
        from typing import Any

        from xape.adapters.openai import DefaultAdapter

        concurrent_count = 0
        peak_concurrent = 0
        lock = asyncio.Lock()

        async def mock_api_call(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal concurrent_count, peak_concurrent
            async with lock:
                concurrent_count += 1
                peak_concurrent = max(peak_concurrent, concurrent_count)
            try:
                await asyncio.sleep(0.01)  # Simulate API latency
                return _make_completion("result")
            finally:
                async with lock:
                    concurrent_count -= 1

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=mock_api_call
            )

            config = _make_config(max_concurrency=2)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            outputs, usage = adapter(
                "prompt", [{"input": f"in_{i}"} for i in range(10)]
            )

            assert len(outputs) == 10
            assert peak_concurrent <= 2

    def test_default_max_concurrency_is_100(self) -> None:
        """Default config should have max_concurrency=100."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            config = _make_config()
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            assert adapter._max_concurrency == 100


class TestPartialFailure:
    """Test failure handling and logging."""

    def test_single_failure_returns_none_for_that_record(self) -> None:
        """If one API call fails, that record's output should be None."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    _make_completion("out_0"),
                    RuntimeError("API error"),
                    _make_completion("out_2"),
                ]
            )

            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=_make_config())
            outputs, usage = adapter(
                "prompt",
                [
                    {"input": "in_0"},
                    {"input": "in_1"},
                    {"input": "in_2"},
                ],
            )

            assert outputs == ["out_0", None, "out_2"]

    def test_single_failure_logs_warning(self) -> None:
        """When one API call fails, logger.warning should be called."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    _make_completion("out_0"),
                    RuntimeError("API error"),
                ]
            )

            with patch("xape.adapters.openai.logger") as mock_logger:
                adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config()
                )
                adapter("prompt", [{"input": "in_0"}, {"input": "in_1"}])

                all_warnings = " ".join(str(c) for c in mock_logger.warning.call_args_list)
                assert mock_logger.warning.called
                assert "API call failed" in all_warnings

    def test_single_failure_logs_summary_with_failed_index(self) -> None:
        """A summary warning listing the failed record index should be emitted."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    _make_completion("out_0"),
                    RuntimeError("API error"),
                    _make_completion("out_2"),
                ]
            )

            with patch("xape.adapters.openai.logger") as mock_logger:
                adapter = DefaultAdapter(
                    optimizer_config=_make_optimizer_config(),
                    config=_make_config(),
                )
                adapter(
                    "prompt",
                    [{"input": "in_0"}, {"input": "in_1"}, {"input": "in_2"}],
                )

                all_warnings = " ".join(str(c) for c in mock_logger.warning.call_args_list)
                assert "1/3" in all_warnings
                assert "[1]" in all_warnings

    def test_all_failures_return_list_of_none(self) -> None:
        """If all API calls fail, result should be all None."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=RuntimeError("API error")
            )

            with patch("xape.adapters.openai.logger"):
                adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config()
                )
                outputs, usage = adapter(
                    "prompt",
                    [
                        {"input": "in_0"},
                        {"input": "in_1"},
                        {"input": "in_2"},
                    ],
                )

                assert outputs == [None, None, None]

    def test_successful_records_unaffected_by_partial_failure(self) -> None:
        """Failure in one record should not affect others."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    RuntimeError("Failed"),
                    _make_completion("success_1"),
                    _make_completion("success_2"),
                ]
            )

            with patch("xape.adapters.openai.logger"):
                adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config()
                )
                outputs, usage = adapter(
                    "prompt",
                    [
                        {"input": "in_0"},
                        {"input": "in_1"},
                        {"input": "in_2"},
                    ],
                )

                assert outputs == [None, "success_1", "success_2"]


class TestLargeScaleInput:
    """Test max_records enforcement."""

    def test_records_at_exact_max_records_is_allowed(self) -> None:
        """Exactly max_records should be allowed without raising."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                return_value=_make_completion("result")
            )

            config = _make_config(max_records=100)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            # Should not raise
            adapter("prompt", [{"input": f"in_{i}"} for i in range(100)])

    def test_records_exceeding_max_records_raises_value_error(self) -> None:
        """Records > max_records should raise ValueError."""
        import pytest

        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            config = _make_config(max_records=100)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)

            with pytest.raises(ValueError, match="exceeds max_records"):
                adapter("prompt", [{"input": f"in_{i}"} for i in range(101)])

    def test_default_max_records_is_10000(self) -> None:
        """Default config max_records should be 10000."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            config = _make_config()
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            assert adapter._max_records == 10000

    def test_empty_records_list_always_allowed(self) -> None:
        """Empty records list should not raise regardless of max_records."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock()

            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(max_records=1)
            )
            # Empty list should never raise
            outputs, usage = adapter("prompt", [])
            assert outputs == []


class TestConfig:
    """Test Config integration with adapter."""

    def test_custom_max_concurrency_stored(self) -> None:
        """Custom max_concurrency should be stored in adapter."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            config = _make_config(max_concurrency=5)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            assert adapter._max_concurrency == 5

    def test_custom_max_records_stored(self) -> None:
        """Custom max_records should be stored in adapter."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI"):
            config = _make_config(max_records=500)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            assert adapter._max_records == 500

    def test_custom_max_concurrency_enforced(self) -> None:
        """Custom max_concurrency should limit concurrent requests."""
        from typing import Any

        from xape.adapters.openai import DefaultAdapter

        concurrent_count = 0
        peak_concurrent = 0
        lock = asyncio.Lock()

        async def mock_api_call(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal concurrent_count, peak_concurrent
            async with lock:
                concurrent_count += 1
                peak_concurrent = max(peak_concurrent, concurrent_count)
            try:
                await asyncio.sleep(0.01)
                return _make_completion("result")
            finally:
                async with lock:
                    concurrent_count -= 1

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                side_effect=mock_api_call
            )

            config = _make_config(max_concurrency=3)
            adapter = DefaultAdapter(optimizer_config=_make_optimizer_config(), config=config)
            adapter("prompt", [{"input": f"in_{i}"} for i in range(20)])

            assert peak_concurrent <= 3


class TestStructuredOutput:
    """Test Pydantic structured outputs."""

    def test_structured_output_returns_pydantic_model(self) -> None:
        """With output_model set, adapter returns Pydantic model instances."""
        from pydantic import BaseModel

        from xape.adapters.openai import DefaultAdapter

        class TestOutput(BaseModel):
            label: int

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Mock the .beta.chat.completions.parse() call
            mock_response = MagicMock()
            mock_response.choices[0].message.parsed = TestOutput(label=1)
            mock_client.beta.chat.completions.parse = AsyncMock(
                return_value=mock_response
            )

            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
                output_model=TestOutput,
            )
            outputs, usage = adapter("prompt", [{"input": "query"}])

        assert len(outputs) == 1
        assert isinstance(outputs[0], TestOutput)
        assert outputs[0].label == 1

    def test_structured_output_calls_beta_parse_api(self) -> None:
        """With output_model set, adapter calls beta.chat.completions.parse()."""
        from pydantic import BaseModel

        from xape.adapters.openai import DefaultAdapter

        class TestOutput(BaseModel):
            label: int

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            mock_response = MagicMock()
            mock_response.choices[0].message.parsed = TestOutput(label=0)
            mock_client.beta.chat.completions.parse = AsyncMock(
                return_value=mock_response
            )

            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
                output_model=TestOutput,
            )
            adapter("My system prompt", [{"input": "user query"}])

        mock_client.beta.chat.completions.parse.assert_called_once_with(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "My system prompt"},
                {"role": "user", "content": "user query"},
            ],
            response_format=TestOutput,
        )

    def test_structured_output_returns_none_on_parse_failure(self) -> None:
        """When parsing fails, adapter returns None."""
        from pydantic import BaseModel

        from xape.adapters.openai import DefaultAdapter

        class TestOutput(BaseModel):
            label: int

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            # Mock parse failure (parsed is None)
            mock_response = MagicMock()
            mock_response.choices[0].message.parsed = None
            mock_client.beta.chat.completions.parse = AsyncMock(
                return_value=mock_response
            )

            with patch("xape.adapters.openai.logger"):
                adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
                    output_model=TestOutput,
                )
                outputs, usage = adapter("prompt", [{"input": "query"}])

        assert outputs == [None]

    def test_without_output_model_uses_string_api(self) -> None:
        """Without output_model, adapter uses regular chat.completions.create()."""
        from xape.adapters.openai import DefaultAdapter

        with patch("xape.adapters.openai.openai.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create = AsyncMock(
                return_value=_make_completion("text output")
            )

            adapter = DefaultAdapter(
                optimizer_config=_make_optimizer_config(),
                config=_make_config(),
                output_model=None,  # No structured output
            )
            outputs, usage = adapter("prompt", [{"input": "query"}])

        assert outputs == ["text output"]
        mock_client.chat.completions.create.assert_called_once()
        mock_client.beta.chat.completions.parse.assert_not_called()
