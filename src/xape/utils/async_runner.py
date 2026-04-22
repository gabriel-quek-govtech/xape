"""Utility for running async coroutines from both sync and async contexts."""

import asyncio
import atexit
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xape-async")


def _shutdown_executor() -> None:
    _executor.shutdown(wait=True)


atexit.register(_shutdown_executor)


def run_async_in_context(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine in a way that works in both sync and async contexts.

    This handles the case where asyncio.run() would fail if called from within
    an existing event loop. It detects whether an event loop is already running
    and uses a thread pool executor if needed.

    Parameters
    ----------
    coro
        The coroutine to run.

    Returns
    -------
    T
        The result of awaiting the coroutine.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    def run_in_thread() -> T:
        return asyncio.run(coro)

    future = _executor.submit(run_in_thread)
    return future.result()
