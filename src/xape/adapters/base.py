from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class AdapterUsage:
    """Token usage from a single adapter call."""

    input_tokens: int
    output_tokens: int


@runtime_checkable
class LLMAdapter(Protocol):
    """Callable protocol for a task-LLM adapter.

    An adapter wraps the LLM system whose prompt is being optimized.
    It is called once per candidate system prompt during Phase 1 of the
    optimization loop, receiving the full batch of dataset records at once.

    Signature::

        adapter(system_prompt, records) -> (system_outputs, usage)

    Parameters
    ----------
    system_prompt:
        The candidate system prompt template being evaluated.  May contain
        ``{placeholder}`` markers that are substituted per-record from the
        record dict (e.g. ``"What is {user}'s view on {statement}"``).
        Records that do not contain a required placeholder key raise
        ``KeyError``.
    records:
        The full list of dataset records from the training split.  Each
        record is a ``dict`` with at minimum an ``"input"`` key (the
        user-facing LLM input).  Additional keys supply values for any
        ``{placeholder}`` markers in *system_prompt*.

    Returns
    -------
    tuple[list[Any], AdapterUsage]
        One output per record (in the same order), plus token usage.
        Outputs may be strings, Pydantic model instances (if the adapter
        uses structured outputs), or any other type compatible with the
        evaluator callable the caller provides.

    Attributes
    ----------
    model:
        The model name used by this adapter (e.g. ``"gpt-4o-mini"``).
        Used by ``run_node`` for cost tracking.  Custom adapters that do
        not expose a ``model`` attribute must pass ``task_model=`` to
        ``run_node`` explicitly.

    Implementing a custom adapter
    -----------------------------
    Any class that exposes ``model: str`` and a ``__call__`` returning
    ``tuple[list[Any], AdapterUsage]`` satisfies this protocol::

        from xape.adapters.base import AdapterUsage

        class MyAdapter:
            model = "my-model"

            def __call__(
                self,
                system_prompt: str,
                records: list[dict[str, Any]],
            ) -> tuple[list[Any], AdapterUsage]:
                outputs = [my_llm(system_prompt, r["input"]) for r in records]
                return outputs, AdapterUsage(input_tokens=0, output_tokens=0)
    """

    @property
    def model(self) -> str: ...

    def __call__(
        self, system_prompt: str, records: list[dict[str, Any]]
    ) -> tuple[list[Any], AdapterUsage]: ...
