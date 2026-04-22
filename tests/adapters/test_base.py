"""Smoke tests for xape.adapters.base — US-007."""

from typing import Any

from xape.adapters.base import AdapterUsage, LLMAdapter


def test_import() -> None:
    assert LLMAdapter is not None


def test_conforming_callable_satisfies_protocol() -> None:
    class MyAdapter:
        model = "test-model"

        def __call__(
            self, system_prompt: str, records: list[dict[str, Any]]
        ) -> tuple[list[Any], AdapterUsage]:
            outputs = [f"{system_prompt} | {r['input']}" for r in records]
            return outputs, AdapterUsage(input_tokens=0, output_tokens=0)

    adapter = MyAdapter()
    assert isinstance(adapter, LLMAdapter)
    assert adapter.model == "test-model"
