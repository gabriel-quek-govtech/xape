import asyncio
import logging
import re
import string
from typing import TYPE_CHECKING, Any

import openai
from pydantic import BaseModel

from xape.adapters.base import AdapterUsage
from xape.resilience.retry import retry
from xape.utils.async_runner import run_async_in_context

if TYPE_CHECKING:
    from xape.config.base import Config
    from xape.config.optimizer import OptimizerConfig

logger = logging.getLogger(__name__)

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _safe_format_map(template: str, mapping: dict[str, Any]) -> str:
    """Replace only simple ``{identifier}`` placeholders, leaving all other braces intact."""
    return _PLACEHOLDER_RE.sub(
        lambda m: str(mapping[m.group(1)]) if m.group(1) in mapping else m.group(0),
        template,
    )


def _check_input_placeholder(system_prompt: str) -> None:
    """Raise ValueError if *system_prompt* contains the reserved ``{input}`` placeholder."""
    try:
        parsed = list(string.Formatter().parse(system_prompt))
    except ValueError:
        return
    for _, field_name, _, _ in parsed:
        if field_name is not None:
            base = field_name.split(".")[0].split("[")[0]
            if base == "input":
                raise ValueError(
                    "system prompt template must not contain '{input}' — "
                    "'input' is reserved as the user-facing LLM input key"
                )


class DefaultAdapter:
    """Built-in OpenAI-compatible adapter for the task LLM.

    Wraps the OpenAI chat completions API to satisfy the ``LLMAdapter``
    protocol.  Completions are gathered concurrently (up to the configured
    max_concurrency limit).

    Parameters
    ----------
    optimizer_config:
        OptimizerConfig providing model name, api_key, and base_url.
    config:
        Config object providing max_concurrency and max_records limits.
    output_model:
        Optional Pydantic model for structured outputs. If provided, the
        adapter uses OpenAI's structured output API to constrain responses
        to this model.
    """

    def __init__(
        self,
        optimizer_config: "OptimizerConfig",
        config: "Config",
        output_model: type[BaseModel] | None = None,
    ) -> None:
        self._model: str = optimizer_config.model
        self._max_concurrency = config.max_concurrency
        self._max_records = config.max_records
        self._client = openai.AsyncOpenAI(
            api_key=optimizer_config.api_key,
            base_url=optimizer_config.base_url,
        )
        self._output_model = output_model

    @property
    def model(self) -> str:
        return self._model

    @retry()
    async def _call_api(
        self, system_prompt: str, record: dict[str, Any]
    ) -> tuple[Any, tuple[int, int]]:
        missing = [p for p in _PLACEHOLDER_RE.findall(system_prompt) if p not in record]
        if missing:
            raise KeyError(f"Record missing required placeholder key(s): {missing}")
        if self._output_model is not None:
            parsed_response = await self._client.beta.chat.completions.parse(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": _safe_format_map(system_prompt, record),
                    },
                    {
                        "role": "user",
                        "content": str(record["input"]),
                    },
                ],
                response_format=self._output_model,
            )
            input_tokens = (
                parsed_response.usage.prompt_tokens if parsed_response.usage else 0
            )
            output_tokens = (
                parsed_response.usage.completion_tokens if parsed_response.usage else 0
            )
            if not parsed_response.choices:
                raise ValueError("OpenAI returned empty choices list")
            return (
                parsed_response.choices[0].message.parsed,
                (input_tokens, output_tokens),
            )
        else:
            text_response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": _safe_format_map(system_prompt, record),
                    },
                    {
                        "role": "user",
                        "content": str(record["input"]),
                    },
                ],
            )
            input_tokens = (
                text_response.usage.prompt_tokens if text_response.usage else 0
            )
            output_tokens = (
                text_response.usage.completion_tokens if text_response.usage else 0
            )
            if not text_response.choices:
                raise ValueError("OpenAI returned empty choices list")
            return (
                text_response.choices[0].message.content,
                (input_tokens, output_tokens),
            )

    async def _complete(
        self, sem: asyncio.Semaphore, system_prompt: str, record: dict[str, Any], record_index: int
    ) -> tuple[Any, tuple[int, int]]:
        async with sem:
            try:
                return await self._call_api(system_prompt, record)
            except Exception as e:
                logger.warning(f"Record {record_index}: API call failed after retries: {e}")
                return (None, (0, 0))

    async def _gather(
        self, system_prompt: str, records: list[dict[str, Any]]
    ) -> tuple[list[Any], AdapterUsage]:
        sem = asyncio.Semaphore(self._max_concurrency)
        results = await asyncio.gather(
            *[self._complete(sem, system_prompt, record, i) for i, record in enumerate(records)]
        )
        outputs = [r[0] for r in results]
        failed_indices = [i for i, out in enumerate(outputs) if out is None]
        if failed_indices:
            logger.warning(
                f"{len(failed_indices)}/{len(records)} record(s) produced no output "
                f"(indices: {failed_indices}); these will appear as None in metric evaluation."
            )
        total_input = sum(r[1][0] for r in results)
        total_output = sum(r[1][1] for r in results)
        return outputs, AdapterUsage(
            input_tokens=total_input, output_tokens=total_output
        )

    def __call__(
        self, system_prompt: str, records: list[dict[str, Any]]
    ) -> tuple[list[Any], AdapterUsage]:
        _check_input_placeholder(system_prompt)
        if len(records) > self._max_records:
            raise ValueError(
                f"records count {len(records)} exceeds max_records {self._max_records}"
            )
        return run_async_in_context(self._gather(system_prompt, records))
