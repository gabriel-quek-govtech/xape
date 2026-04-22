"""Optimizer LLM implementation using OpenAI SDK."""

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any, Callable, cast

import openai
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig
from xape.phases.schemas import AnalyzeResponse, EnhanceResponse
from xape.resilience.retry import retry, retry_on_validation_error
from xape.utils.async_runner import run_async_in_context

logger = logging.getLogger(__name__)


@dataclass
class OptimizerUsage:
    """Token usage from optimizer LLM calls."""

    input_tokens: int
    output_tokens: int


class _PromptStrategy(BaseModel):
    """A single prompt improvement strategy."""

    explanation: str
    updated_system_prompt: str


class _PromptStrategies(BaseModel):
    """Structured output schema for enhance() — wraps list for top-level object requirement."""

    strategies: list[_PromptStrategy]


# Generalized prompt templates for Phase 3 error analysis
_SYSTEMIC_ISSUES_PROMPT = """
INSTRUCTIONS:
1. The user will provide a list of errors made by an LLM on a task.
2. Each error record contains:
   - Input: the input given to the LLM
   - Expected: the correct output (ground truth label)
   - Actual: the LLM's output (which was wrong)
3. Identify the main systematic failure patterns across all errors.
   A pattern is a recurring type of mistake, not a one-off.
4. For each pattern, provide:
   - pattern_name: a short, descriptive label
   - description: a clear explanation of the failure mode and why it causes errors
   - example_inputs: a few representative inputs that illustrate this pattern
5. Conclude with a brief overall summary of the LLM's main weaknesses.
""".strip()

_CASE_LEVEL_ANALYSIS_PROMPT = """
INSTRUCTIONS:
1. The user will provide a list of errors made by an LLM on a task.
2. Each error record contains:
   - Input: the input given to the LLM
   - Expected: the correct output (ground truth label)
   - Actual: the LLM's output (which was wrong)
3. For each error, diagnose specifically why the LLM made that mistake. Address:
   - What is misleading or ambiguous about the input in relation to the expected output?
   - Was the LLM's output plausible but ultimately incorrect, or was it a clear mistake?
   - What would the correct reasoning have been?
4. For each error, provide:
   - record_number: the index of the error (e.g., "Record 1")
   - diagnosis: a concise explanation of the likely cause of the error for that specific case
""".strip()

_PROMPT_ENHANCEMENT_PROMPT = """
INSTRUCTIONS:
You are a prompt engineer tasked with improving a system prompt based on error analysis.

CONTEXT:
You are given:
- The current system prompt (below, after "CURRENT SYSTEM PROMPT:")
- A summary of systemic issues: recurring failure patterns observed during testing
{case_level_context}

YOUR TASK:
Generate up to {max_branching_factor} distinct strategies to improve the system prompt to address the identified failure patterns.
Each strategy proposes a targeted set of amendments and the resulting improved prompt.

REQUIREMENTS FOR EACH STRATEGY:
1. Address one or more of the identified systemic issues
2. Provide clear reasoning for why this strategy targets the root cause
3. Produce a complete, standalone improved system prompt (not a patch)
   - The prompt must be self-contained and operational without external context
   - Do not embed error analysis or systemic issues into the improved prompt
   - Preserve all essential task logic and context from the original
   - The improved prompt may contain the same string formatting placeholders as the original, or a subset of them
   - Do not add any new placeholders beyond what exists in the original prompt
4. Keep the prompt concise; avoid unnecessary length or redundancy
5. Strategies should use different approaches where feasible—avoid duplicate logic across them

OUTPUT FORMAT:
Return your response in the `strategies` field as a list. Each strategy has:
- `explanation`: Prose explanation of this strategy, why it addresses the issues, and how it differs from other strategies
- `updated_system_prompt`: The complete improved system prompt

If no viable improvements can be found, return an empty `strategies` list.

CURRENT SYSTEM PROMPT:
{system_prompt}

SYSTEMIC ISSUES:
{systemic_issues}

{case_level_section}

Generate up to {max_branching_factor} strategies:
""".strip()


@retry()
def _call_llm_sync(
    client: openai.OpenAI, model: str, messages: list[ChatCompletionMessageParam]
) -> Any:
    return client.chat.completions.create(model=model, messages=messages)


def _format_errors(errors: list[dict[str, Any]], start_index: int = 1) -> str:
    """Format error records into a numbered list for LLM analysis.

    Parameters
    ----------
    errors
        List of dicts with 'input', 'output', 'label' keys.
    start_index
        Starting record number (for global numbering across batches).

    Returns
    -------
    str
        Formatted string with numbered error records.
    """
    lines = []
    for i, record in enumerate(errors, start=start_index):
        lines.append(f"Record {i}:")
        lines.append(f"  Input:    {record['input']}")
        lines.append(f"  Expected: {record['label']}")
        lines.append(f"  Actual:   {record['output']}")
    return "\n".join(lines)


async def _call_llm_batch_async(
    client: openai.OpenAI,
    model: str,
    batch_records: list[dict[str, Any]],
    batch_num: int,
    total_batches: int,
    start_record_num: int,
    semaphore: asyncio.Semaphore,
) -> tuple[str | None, OptimizerUsage]:
    """Call LLM for a single batch of records (async with semaphore).

    Parameters
    ----------
    client
        OpenAI client instance.
    model
        Model name to use.
    batch_records
        Records in this batch.
    batch_num
        Batch number (for logging).
    total_batches
        Total number of batches (for logging).
    start_record_num
        Starting record number for global numbering.
    semaphore
        Asyncio semaphore to limit concurrency.

    Returns
    -------
    tuple[str | None, OptimizerUsage]
        (LLM response content, usage) or (None, usage) if the call failed.
    """
    async with semaphore:
        try:
            # Format records with global numbering
            formatted_batch = _format_errors(
                batch_records, start_index=start_record_num
            )

            # Make LLM call (run in executor to avoid blocking)
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                lambda: _call_llm_sync(
                    client,
                    model,
                    [
                        {
                            "role": "system",
                            "content": _CASE_LEVEL_ANALYSIS_PROMPT,
                        },
                        {"role": "user", "content": formatted_batch},
                    ],
                ),
            )
            if not response.choices:
                raise ValueError(f"Case-level analysis batch {batch_num}/{total_batches}: OpenAI returned empty choices list")
            content = response.choices[0].message.content
            if content is None:
                logger.warning(
                    f"Case-level analysis batch {batch_num}/{total_batches} returned empty response"
                )
                return None, OptimizerUsage(input_tokens=0, output_tokens=0)
            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = (
                response.usage.completion_tokens if response.usage else 0
            )
            return (
                cast(str, content).strip(),
                OptimizerUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                ),
            )
        except Exception as e:
            logger.warning(
                f"Case-level analysis batch {batch_num}/{total_batches} failed: {e}"
            )
            return None, OptimizerUsage(input_tokens=0, output_tokens=0)


class OptimizerLLM:
    """Optimizer LLM for Phase 3 (error analysis) and Phase 4 (enhancement).

    Uses the OpenAI SDK to call a language model for structured error
    analysis and prompt improvement recommendations.
    """

    def __init__(self, optimizer_config: OptimizerConfig, search_config: Config):
        """Initialize the optimizer LLM.

        Parameters
        ----------
        optimizer_config
            OptimizerConfig with model, api_key, and optional base_url.
        search_config
            Search Config with case_level_analysis, max_branching_factor, max_concurrency.
        """
        self.optimizer_config = optimizer_config
        self.search_config = search_config
        self.case_level_analysis = search_config.case_level_analysis
        self.max_branching_factor = search_config.max_branching_factor
        self.max_concurrency = search_config.max_concurrency
        self.client = openai.OpenAI(
            api_key=optimizer_config.api_key,
            base_url=optimizer_config.base_url,
        )

    @retry_on_validation_error(max_retries=2, base_delay=1.0)
    @retry()
    def analyze(
        self,
        records: list[dict[str, Any]],
        error_detector: Callable[[Any, Any], bool] | None = None,
    ) -> tuple[AnalyzeResponse, OptimizerUsage]:
        """Analyze errors via the optimizer LLM (Phase 3).

        Parameters
        ----------
        records
            List of dicts with 'input', 'output', 'label' keys.
        error_detector
            Optional callable to detect errors: Callable[[output, label], bool].
            If None, defaults to `output != label`.

        Returns
        -------
        tuple
            (analysis_dict, usage) where analysis_dict has keys 'systemic_issues' (str)
            and 'case_level_error_analysis' (str | None), and usage is OptimizerUsage.
        """
        # Filter to errors only (where output != label)
        if error_detector is None:
            def _default_error_detector(output: Any, label: Any) -> bool:
                """Default error detector: case-insensitive exact-match (mirrors exact_match_metric)."""
                return str(output).strip().lower() != str(label).strip().lower()
            _is_error: Callable[[Any, Any], bool] = _default_error_detector
        else:
            _is_error = error_detector

        errors = [
            r for r in records if _is_error(r.get("output"), r.get("label"))
        ]

        total_input_tokens = 0
        total_output_tokens = 0

        # Handle case with no errors
        if not errors:
            return (
                AnalyzeResponse(
                    systemic_issues="No errors to analyze.",
                    case_level_error_analysis=None,
                ),
                OptimizerUsage(input_tokens=0, output_tokens=0),
            )

        # Sample to max errors (if cap is set)
        total_errors = len(errors)
        max_errors = self.optimizer_config.max_errors_per_analysis
        if max_errors is not None and total_errors > max_errors:
            sampled_errors = random.Random(self.optimizer_config.seed).sample(errors, max_errors)
        else:
            sampled_errors = errors

        # Format errors for systemic analysis
        formatted_errors = _format_errors(sampled_errors)

        # Add preamble if sampling occurred
        if max_errors is not None and total_errors > max_errors:
            formatted_errors = (
                f"Note: the following is a random sample of {len(sampled_errors)} "
                f"out of {total_errors} total errors.\n\n{formatted_errors}"
            )

        # First LLM call: systemic issues analysis
        systemic_response = self.client.chat.completions.create(
            model=self.optimizer_config.model,
            messages=[
                {"role": "system", "content": _SYSTEMIC_ISSUES_PROMPT},
                {"role": "user", "content": formatted_errors},
            ],
        )
        if not systemic_response.choices:
            raise ValueError("Phase 3 systemic issues: OpenAI returned empty choices list")
        systemic_content = systemic_response.choices[0].message.content
        if systemic_content is None:
            raise ValueError(
                "Phase 3 systemic issues LLM returned empty response"
            )
        systemic_issues = systemic_content.strip()
        if systemic_response.usage:
            total_input_tokens += systemic_response.usage.prompt_tokens
            total_output_tokens += systemic_response.usage.completion_tokens

        # Second: case-level analysis (only if enabled)
        case_level_error_analysis = None
        if self.case_level_analysis:
            case_level_error_analysis, case_usage = (
                self._analyze_case_level_async(sampled_errors)
            )
            total_input_tokens += case_usage.input_tokens
            total_output_tokens += case_usage.output_tokens

        return (
            AnalyzeResponse(
                systemic_issues=systemic_issues,
                case_level_error_analysis=case_level_error_analysis,
            ),
            OptimizerUsage(
                input_tokens=total_input_tokens, output_tokens=total_output_tokens
            ),
        )

    def _analyze_case_level_async(
        self, errors: list[dict[str, Any]]
    ) -> tuple[str | None, OptimizerUsage]:
        """Analyze errors at case level using async batching.

        Parameters
        ----------
        errors
            Error records to analyze (already sampled).

        Returns
        -------
        tuple[str | None, OptimizerUsage]
            (Concatenated case-level analysis, usage) or (None, usage) if all batches failed.
        """
        batch_size = self.optimizer_config.batch_size
        batches = [
            errors[i : i + batch_size]
            for i in range(0, len(errors), batch_size)
        ]

        if not batches:
            return None, OptimizerUsage(input_tokens=0, output_tokens=0)

        # Run async batching, handling both sync and async contexts
        results = run_async_in_context(
            self._run_batch_analysis(batches, self.max_concurrency)
        )

        # Filter out None results (failed batches)
        successful_results = [r for r in results if r[0] is not None]

        # Log if there were failures
        failed_count = len(results) - len(successful_results)
        if failed_count == len(results):
            # All batches failed
            logger.warning(
                f"All {len(results)} case-level batches failed; case_level_error_analysis = None"
            )
            return None, OptimizerUsage(input_tokens=0, output_tokens=0)
        elif failed_count > 0:
            logger.warning(
                f"{failed_count}/{len(results)} case-level batches failed; returning partial results"
            )

        # Concatenate results and sum usage
        analysis_text = (
            "\n\n".join(cast(str, r[0]) for r in successful_results)
            if successful_results
            else None
        )
        total_input = sum(r[1].input_tokens for r in successful_results)
        total_output = sum(r[1].output_tokens for r in successful_results)

        return analysis_text, OptimizerUsage(
            input_tokens=total_input, output_tokens=total_output
        )

    async def _run_batch_analysis(
        self, batches: list[list[dict[str, Any]]], max_concurrency: int
    ) -> list[tuple[str | None, OptimizerUsage]]:
        """Run all batches concurrently with concurrency limit.

        Parameters
        ----------
        batches
            List of error batches.
        max_concurrency
            Maximum concurrent calls.

        Returns
        -------
        list of tuple[str | None, OptimizerUsage]
            Results for each batch (None for failed batches).
        """
        semaphore = asyncio.Semaphore(max_concurrency)
        total_batches = len(batches)

        tasks = []
        record_num = 1
        for batch_num, batch in enumerate(batches, start=1):
            task = _call_llm_batch_async(
                client=self.client,
                model=self.optimizer_config.model,
                batch_records=batch,
                batch_num=batch_num,
                total_batches=total_batches,
                start_record_num=record_num,
                semaphore=semaphore,
            )
            tasks.append(task)
            record_num += len(batch)

        # Run all tasks concurrently
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return results

    @retry_on_validation_error(max_retries=2, base_delay=1.0)
    @retry()
    def enhance(
        self,
        system_prompt: str,
        systemic_issues: str,
        case_level_error_analysis: str | None,
    ) -> tuple[EnhanceResponse, OptimizerUsage]:
        """Generate prompt enhancement candidates via the optimizer LLM (Phase 4).

        Parameters
        ----------
        system_prompt
            The current system prompt being tested.
        systemic_issues
            From Phase 3: high-level error patterns.
        case_level_error_analysis
            From Phase 3: per-case analysis (optional).

        Returns
        -------
        tuple
            (enhancement_dict, usage) where enhancement_dict has keys 'explanations' (str)
            and 'updated_system_prompts' (list[str]), and usage is OptimizerUsage.
        """
        # Build conditional sections
        case_level_context = (
            "- Optional: detailed case-level error analysis explaining specific failures\n"
            if case_level_error_analysis
            else ""
        )
        case_level_section = (
            f"CASE-LEVEL ERROR ANALYSIS:\n{case_level_error_analysis}\n\n"
            if case_level_error_analysis
            else ""
        )

        prompt_text = _PROMPT_ENHANCEMENT_PROMPT.format(
            case_level_context=case_level_context,
            max_branching_factor=self.max_branching_factor,
            system_prompt=system_prompt,
            systemic_issues=systemic_issues,
            case_level_section=case_level_section,
        )

        # Call the optimizer LLM with structured output
        response = self.client.beta.chat.completions.parse(
            model=self.optimizer_config.model,
            messages=[
                {"role": "user", "content": prompt_text},
            ],
            response_format=_PromptStrategies,
        )

        if not response.choices:
            raise ValueError("Phase 4 enhance: OpenAI returned empty choices list")
        message = response.choices[0].message
        if message.refusal:
            raise ValueError(
                f"Phase 4 LLM refused to generate strategies: {message.refusal}"
            )
        if message.parsed is None:
            raise ValueError("Phase 4 LLM returned no parsed response")

        strategies = message.parsed.strategies
        explanations = [s.explanation for s in strategies]
        updated_prompts = [s.updated_system_prompt for s in strategies]

        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        usage = OptimizerUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

        return (
            EnhanceResponse(
                explanations="\n\n".join(explanations),
                updated_system_prompts=updated_prompts,
            ),
            usage,
        )
