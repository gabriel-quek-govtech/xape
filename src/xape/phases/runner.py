from typing import Any

from xape.adapters.base import AdapterUsage, LLMAdapter


class AdapterError(Exception):
    """Raised when the task LLM adapter fails to generate outputs."""

    pass


def run(
    adapter: LLMAdapter, system_prompt: str, records: list[dict[str, Any]]
) -> tuple[list[Any], AdapterUsage]:
    """Phase 1: run the task LLM over all training records.

    Parameters
    ----------
    adapter:
        Callable satisfying the LLMAdapter protocol.
    system_prompt:
        The candidate system prompt template being evaluated.
    records:
        Full list of training records.  Each record is a ``dict`` with at
        minimum an ``"input"`` key; additional keys supply values for any
        ``{placeholder}`` markers in *system_prompt*.

    Returns
    -------
    tuple[list[Any], AdapterUsage]
        Tuple of (outputs, usage).

    Raises
    ------
    AdapterError
        If the adapter fails to generate outputs.
    """
    try:
        outputs, usage = adapter(system_prompt, records)
        return outputs, usage
    except Exception as e:
        raise AdapterError(
            f"Adapter failed to generate outputs for {len(records)} record(s). "
            f"System prompt: {system_prompt[:150]}{'...' if len(system_prompt) > 150 else ''} "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e
