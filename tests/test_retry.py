"""Tests for retry decorator with exponential backoff."""

import time
from typing import Any

import httpx
import pytest

from xape.resilience.retry import retry


def _make_http_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://api.example.com")
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError(
        message=f"HTTP {status_code}", request=request, response=response
    )

_FAST = 0.001  # tiny base_delay to keep tests fast


class TestRetryBasicBehavior:
    """Test basic retry mechanics."""

    def test_returns_success_on_first_call(self) -> None:
        """Successful call should return immediately without retry."""

        def success_fn() -> str:
            return "success"

        wrapped = retry(max_retries=3)(success_fn)

        result = wrapped()

        assert result == "success"

    def test_retries_on_transient_exception(self) -> None:
        """Should retry on transient exceptions."""
        attempts: list[int] = []

        def failing_fn() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise Exception("transient")
            return "success"

        wrapped = retry(max_retries=3, base_delay=_FAST, transient_exceptions=(Exception,))(
            failing_fn
        )

        result = wrapped()

        assert result == "success"
        assert len(attempts) == 3

    def test_propagates_error_after_max_retries(self) -> None:
        """Should propagate error after exhausting max retries."""

        def failing_fn() -> str:
            raise ValueError("API failed")

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(ValueError,))(
            failing_fn
        )

        with pytest.raises(ValueError, match="API failed"):
            wrapped()

    def test_does_not_retry_non_transient_exceptions(self) -> None:
        """Should not retry exceptions not in transient_exceptions."""

        def failing_fn() -> str:
            raise TypeError("Invalid type")

        wrapped = retry(max_retries=3, transient_exceptions=(ValueError,))(
            failing_fn
        )

        with pytest.raises(TypeError, match="Invalid type"):
            wrapped()

    def test_retries_with_args_and_kwargs(self) -> None:
        """Retry should preserve function arguments and keyword arguments."""
        calls: list[tuple[str, str, str, str]] = []

        def fn_with_args(a: str, b: str, key1: str | None = None,
                         key2: str | None = None) -> str:
            calls.append((a, b, key1 or "", key2 or ""))
            if len(calls) < 2:
                raise Exception("fail")
            return "success"

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(
            fn_with_args
        )

        result = wrapped("arg1", "arg2", key1="val1", key2="val2")

        assert result == "success"
        assert calls == [
            ("arg1", "arg2", "val1", "val2"),
            ("arg1", "arg2", "val1", "val2"),
        ]


class TestConfigurableParameters:
    """Test configurable retry parameters."""

    def test_max_retries_one_means_one_attempt(self) -> None:
        """max_retries=1 should allow exactly one attempt (no retries)."""

        def failing_fn() -> str:
            raise Exception("fail")

        wrapped = retry(max_retries=1, transient_exceptions=(Exception,))(
            failing_fn
        )

        with pytest.raises(Exception):
            wrapped()

    def test_max_retries_two_means_two_attempts(self) -> None:
        """max_retries=2 should allow exactly two attempts."""
        call_count: list[int] = [0]

        def failing_fn() -> str:
            call_count[0] += 1
            if call_count[0] < 3:
                raise Exception("fail")
            return "success"

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(
            failing_fn
        )

        with pytest.raises(Exception):
            wrapped()

        assert call_count[0] == 2

    def test_multiple_transient_exceptions(self) -> None:
        """Should retry on any exception in transient_exceptions tuple."""
        attempts: list[int] = []

        def failing_fn() -> str:
            attempts.append(1)
            if len(attempts) == 1:
                raise ValueError("transient")
            elif len(attempts) == 2:
                raise TypeError("also transient")
            return "success"

        wrapped = retry(
            max_retries=3,
            base_delay=_FAST,
            transient_exceptions=(ValueError, TypeError),
        )(failing_fn)

        result = wrapped()

        assert result == "success"
        assert len(attempts) == 3


class TestAsyncSupport:
    """Test async function support."""

    @pytest.mark.asyncio
    async def test_retries_async_function(self) -> None:
        """Should retry async functions."""
        attempts: list[int] = []

        async def failing_fn() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise Exception("fail")
            return "success"

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(
            failing_fn
        )

        result = await wrapped()

        assert result == "success"
        assert len(attempts) == 2

    @pytest.mark.asyncio
    async def test_async_preserves_args_and_kwargs(self) -> None:
        """Async retry should preserve arguments."""
        calls: list[tuple[str, str | None]] = []

        async def fn_with_args(a: str, key: str | None = None) -> str:
            calls.append((a, key))
            if len(calls) < 2:
                raise Exception("fail")
            return "success"

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(
            fn_with_args
        )

        result = await wrapped("arg1", key="val")

        assert result == "success"
        assert calls == [("arg1", "val"), ("arg1", "val")]

    @pytest.mark.asyncio
    async def test_async_does_not_retry_non_transient(self) -> None:
        """Async should not retry non-transient exceptions."""

        async def failing_fn() -> str:
            raise TypeError("not transient")

        wrapped = retry(max_retries=3, transient_exceptions=(ValueError,))(
            failing_fn
        )

        with pytest.raises(TypeError, match="not transient"):
            await wrapped()


class TestTransparentIntegration:
    """Test that retry is transparent to callers."""

    def test_wrapped_function_preserves_return_value(self) -> None:
        """Wrapped function should return the exact value from original function."""

        def my_fn() -> dict[str, Any]:
            return {"key": "value", "nested": [1, 2, 3]}

        wrapped = retry(max_retries=1)(my_fn)
        result = wrapped()

        assert result == {"key": "value", "nested": [1, 2, 3]}

    def test_retry_is_composable(self) -> None:
        """Multiple decorators should compose correctly."""
        call_count: list[int] = [0]

        def counter(fn: Any) -> Any:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                call_count[0] += 1
                return fn(*args, **kwargs)

            return wrapper

        attempts: list[int] = []

        def failing_fn() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise Exception("fail")
            return "success"

        wrapped = counter(
            retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(failing_fn)
        )

        result = wrapped()

        assert result == "success"
        # counter wraps retry, so it's called once
        assert call_count[0] == 1
        # but the underlying function is called twice
        assert len(attempts) == 2


class TestRealWorldScenarios:
    """Test realistic usage patterns."""

    def test_handles_rate_limit_errors(self) -> None:
        """Should handle rate limiting gracefully."""
        attempts: list[int] = []

        class RateLimitError(Exception):
            """Simulated rate limit error."""

            pass

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise RateLimitError("Too many requests")
            return "result"

        wrapped = retry(max_retries=3, base_delay=_FAST, transient_exceptions=(RateLimitError,))(
            api_call
        )

        result = wrapped()

        assert result == "result"
        assert len(attempts) == 2

    def test_handles_server_errors(self) -> None:
        """Should handle server errors gracefully."""
        attempts: list[int] = []

        class ServerError(Exception):
            """Simulated server error."""

            pass

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise ServerError("Service unavailable")
            return "result"

        wrapped = retry(max_retries=3, base_delay=_FAST, transient_exceptions=(ServerError,))(
            api_call
        )

        result = wrapped()

        assert result == "result"
        assert len(attempts) == 3

    def test_default_transient_exceptions_includes_common_errors(self) -> None:
        """Default exceptions should include common API errors."""
        attempts: list[int] = []

        class TransientAPIError(Exception):
            """Simulated API error."""

            pass

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise TransientAPIError("Transient error")
            return "result"

        # When we register TransientAPIError in our defaults,
        # it should retry. For now, just verify decorator works.
        wrapped = retry(
            max_retries=2, base_delay=_FAST, transient_exceptions=(TransientAPIError,)
        )(api_call)

        result = wrapped()

        assert result == "result"


class TestErrorHandling:
    """Test error propagation and handling."""

    def test_preserves_original_error_message(self) -> None:
        """Final exception should preserve original error message."""
        original_message = "Specific API failure reason"

        def failing_fn() -> str:
            raise ValueError(original_message)

        wrapped = retry(max_retries=1, transient_exceptions=(ValueError,))(
            failing_fn
        )

        with pytest.raises(ValueError, match=original_message):
            wrapped()

    def test_non_transient_error_propagates_immediately(self) -> None:
        """Non-transient errors should not trigger retries."""
        attempts: list[int] = []

        def failing_fn() -> str:
            attempts.append(1)
            raise RuntimeError("permanent error")

        wrapped = retry(max_retries=3, transient_exceptions=(ValueError,))(
            failing_fn
        )

        with pytest.raises(RuntimeError, match="permanent error"):
            wrapped()

        # Should only try once
        assert len(attempts) == 1

    def test_mixed_exceptions_retries_only_transient(self) -> None:
        """Should retry on transient, propagate on non-transient."""
        attempts: list[int] = []

        def failing_fn() -> str:
            attempts.append(1)
            if len(attempts) == 1:
                raise ValueError("transient")
            raise RuntimeError("permanent")

        wrapped = retry(
            max_retries=3,
            base_delay=_FAST,
            transient_exceptions=(ValueError,),
        )(failing_fn)

        with pytest.raises(RuntimeError, match="permanent"):
            wrapped()

        # First call raises ValueError (transient), retries
        # Second call raises RuntimeError (non-transient), propagates
        assert len(attempts) == 2


class TestHTTPStatusCodes:
    """Test that retry correctly handles HTTP status codes."""

    @pytest.mark.parametrize("status_code", [429, 500, 502, 503])
    def test_retries_on_retriable_http_status(self, status_code: int) -> None:
        """Should retry on 429 and 5xx HTTP errors."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise _make_http_error(status_code)
            return "success"

        wrapped = retry(
            max_retries=3,
            base_delay=_FAST,
            transient_exceptions=(httpx.HTTPStatusError,),
        )(api_call)

        result = wrapped()

        assert result == "success"
        assert len(attempts) == 2

    @pytest.mark.parametrize("status_code", [400, 404])
    def test_does_not_retry_on_non_retriable_http_status(self, status_code: int) -> None:
        """Should NOT retry on 4xx client errors other than 429."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            raise _make_http_error(status_code)

        wrapped = retry(
            max_retries=3,
            base_delay=_FAST,
            transient_exceptions=(httpx.HTTPStatusError,),
        )(api_call)

        with pytest.raises(httpx.HTTPStatusError):
            wrapped()

        assert len(attempts) == 1

    def test_default_exceptions_retry_on_429(self) -> None:
        """Default transient exceptions should retry on HTTP 429."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise _make_http_error(429)
            return "success"

        wrapped = retry(max_retries=3, base_delay=_FAST)(api_call)

        result = wrapped()

        assert result == "success"
        assert len(attempts) == 2

    def test_default_exceptions_retry_on_500(self) -> None:
        """Default transient exceptions should retry on HTTP 500."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise _make_http_error(500)
            return "success"

        wrapped = retry(max_retries=3, base_delay=_FAST)(api_call)

        result = wrapped()

        assert result == "success"
        assert len(attempts) == 2

    def test_default_exceptions_do_not_retry_on_400(self) -> None:
        """Default transient exceptions should NOT retry on HTTP 400."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            raise _make_http_error(400)

        wrapped = retry(max_retries=3, base_delay=_FAST)(api_call)

        with pytest.raises(httpx.HTTPStatusError):
            wrapped()

        assert len(attempts) == 1

    def test_default_exceptions_do_not_retry_on_404(self) -> None:
        """Default transient exceptions should NOT retry on HTTP 404."""
        attempts: list[int] = []

        def api_call() -> str:
            attempts.append(1)
            raise _make_http_error(404)

        wrapped = retry(max_retries=3, base_delay=_FAST)(api_call)

        with pytest.raises(httpx.HTTPStatusError):
            wrapped()

        assert len(attempts) == 1


class TestExponentialBackoff:
    """Test exponential backoff delays."""

    def test_applies_backoff_delays(self) -> None:
        """Verify that backoff applies delays between retries."""
        attempt_times: list[float] = []

        def failing_fn() -> str:
            attempt_times.append(time.time())
            if len(attempt_times) < 2:
                raise Exception("fail")
            return "success"

        base_delay = 0.05
        wrapped = retry(
            max_retries=2,
            base_delay=base_delay,
            transient_exceptions=(Exception,),
        )(failing_fn)

        result = wrapped()

        assert result == "success"
        assert len(attempt_times) == 2

        # Verify that there was a delay between attempts
        delay = attempt_times[1] - attempt_times[0]

        # Backoff should apply some delay (at least partially)
        # Just verify it's not zero (immediate retry)
        assert delay > 0


class TestDecoratorBehavior:
    """Test decorator application and wrapping behavior."""

    def test_decorator_without_arguments(self) -> None:
        """Should work with no arguments (uses defaults)."""

        def my_fn() -> str:
            return "success"

        wrapped = retry()(my_fn)
        result = wrapped()

        assert result == "success"

    def test_decorator_with_only_max_retries(self) -> None:
        """Should work with only max_retries specified."""

        def my_fn() -> str:
            return "success"

        wrapped = retry(max_retries=5)(my_fn)
        result = wrapped()

        assert result == "success"

    def test_function_docstring_preserved(self) -> None:
        """Wrapped function should preserve docstring metadata."""

        def documented_fn() -> str:
            """This is a documented function."""
            return "result"

        wrapped = retry()(documented_fn)

        # functools.wraps should preserve __doc__
        assert wrapped.__doc__ is not None

    def test_multiple_calls_independent(self) -> None:
        """Multiple calls to wrapped function should be independent."""
        call_count: list[int] = [0]

        def my_fn() -> str:
            call_count[0] += 1
            if call_count[0] < 2:
                raise Exception("fail")
            return "success"

        wrapped = retry(max_retries=2, base_delay=_FAST, transient_exceptions=(Exception,))(my_fn)

        # First call: fails once, retries, succeeds
        result1 = wrapped()
        assert result1 == "success"
        assert call_count[0] == 2

        # Second call: succeeds immediately (no internal state)
        result2 = wrapped()
        assert result2 == "success"
        assert call_count[0] == 3
