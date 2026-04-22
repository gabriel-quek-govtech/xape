"""Retry decorator with exponential backoff for transient API failures."""

import logging
from typing import Callable, ParamSpec, TypeVar

import backoff

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    transient_exceptions: tuple[type[Exception], ...] | None = None,
    giveup: Callable[[BaseException], bool] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to retry a function with exponential backoff on transient errors.

    Retries the decorated function on specified transient exceptions using
    exponential backoff timing. Each retry waits for approximately
    base_delay * (2 ** attempt_number) seconds.

    Transparently supports both sync and async functions.

    Parameters
    ----------
    max_retries
        Maximum number of total attempts (including the initial attempt).
        For example, max_retries=3 means up to 3 total attempts.
    base_delay
        Initial delay (in seconds) before the first retry.
        Subsequent retries use exponential backoff: base_delay * 2^n.
    transient_exceptions
        Tuple of exception types to catch and retry on.
        Only these exceptions trigger retries; others propagate immediately.
        If None, defaults to common API transient errors.
    giveup
        Optional callable that receives an exception and returns True if
        retrying should stop immediately (before max_retries is reached).
        If None, defaults to giving up on non-retriable HTTP status codes
        (i.e., 4xx except 429; 429 and 5xx are always retried).

    Returns
    -------
    Callable
        Decorated function that implements retry logic.

    Examples
    --------
    Basic sync function with default settings:
    >>> @retry()
    ... def call_api():
    ...     return requests.get("https://api.example.com/data").json()

    With custom parameters:
    >>> @retry(max_retries=5, base_delay=0.5)
    ... def call_llm(prompt):
    ...     return client.chat.completions.create(prompt=prompt)

    Retry on specific exceptions:
    >>> from openai import RateLimitError
    >>> @retry(transient_exceptions=(RateLimitError,))
    ... async def optimized_call():
    ...     return await optimizer.enhance(...)
    """
    if transient_exceptions is None:
        transient_exceptions = _default_transient_exceptions()
    if giveup is None:
        giveup = _should_giveup_on_http_error

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        retry_decorator = backoff.on_exception(
            backoff.expo,
            exception=transient_exceptions,
            max_tries=max_retries,
            factor=base_delay,
            base=2,
            logger=logger,
            giveup=giveup,
        )
        return retry_decorator(func)

    return decorator


def retry_on_validation_error(
    max_retries: int = 2,
    base_delay: float = 1.0,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry on Pydantic ValidationError with constant backoff.

    Used for LLM response format mismatches. If the LLM returns an incorrect
    response format, retrying might help it correct itself. Uses constant backoff
    (not exponential) since this is not a resource exhaustion issue.

    Parameters
    ----------
    max_retries
        Total attempts (default 2 = initial + 1 retry).
    base_delay
        Constant delay between retries (in seconds).

    Returns
    -------
    Callable
        Decorated function that implements retry logic.

    Examples
    --------
    Retry on LLM response format errors:
    >>> from pydantic import ValidationError
    >>> @retry_on_validation_error(max_retries=2, base_delay=1.0)
    ... def enhance_prompt():
    ...     return optimizer.enhance(...)
    """
    from pydantic import ValidationError

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        retry_decorator = backoff.on_exception(
            backoff.constant,
            exception=ValidationError,
            max_tries=max_retries,
            interval=base_delay,
            logger=logger,
        )
        return retry_decorator(func)

    return decorator


def _should_giveup_on_http_error(exc: BaseException) -> bool:
    """Return True (give up) for non-retriable HTTP status codes.

    Retries are allowed for 429 (rate limit) and 5xx (server errors).
    All other 4xx client errors are considered permanent failures.
    """
    try:
        import httpx

        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            return not (status_code == 429 or 500 <= status_code < 600)
    except ImportError:
        pass
    return False


def _default_transient_exceptions() -> tuple[type[Exception], ...]:
    """Return a tuple of common transient API exceptions.

    Includes:
    - OpenAI SDK errors (RateLimitError, APIError)
    - HTTP status errors from httpx
    """
    exceptions: list[type[Exception]] = []

    # OpenAI errors
    try:
        from openai import APIError, RateLimitError

        exceptions.extend([RateLimitError, APIError])
    except ImportError:
        pass

    # httpx errors
    try:
        import httpx

        exceptions.extend([httpx.HTTPStatusError, httpx.ConnectError, httpx.TimeoutException])
    except ImportError:
        pass

    # Fallback to base Exception if nothing was imported
    if not exceptions:
        exceptions.append(Exception)

    return tuple(exceptions)
