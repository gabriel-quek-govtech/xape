from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from xape.adapters.base import LLMAdapter


@runtime_checkable
class EvaluatorPreprocessor(Protocol):
    """Callable protocol for preprocessing system outputs before metric evaluation.

    An evaluator preprocessor transforms raw adapter outputs into the format
    your metric callable expects. Applied between Phase 1 (adapter) and
    Phase 2 (metric evaluation).

    Use this to unwrap Pydantic model instances, extract fields from dicts,
    or any other transformation needed before the metric computes scores.

    Signature::

        preprocessor(system_outputs) -> processed_outputs

    Parameters
    ----------
    system_outputs:
        Raw list of outputs from the task LLM adapter, one per record.
        May contain strings, Pydantic model instances, dicts, or any mix.

    Returns
    -------
    list[Any]
        Preprocessed outputs ready for the metric callable. The list
        length must match the input list length, in the same order.

    Implementing a custom preprocessor
    ------------------------------------
    Any callable that accepts a list and returns a list satisfies this
    protocol — no subclassing required::

        from pydantic import BaseModel

        class AnalysisResult(BaseModel):
            system_output: str
            confidence: float

        def extract_system_output(system_outputs: list[Any]) -> list[Any]:
            return [
                o.system_output if isinstance(o, AnalysisResult) else o
                for o in system_outputs
            ]

        # Use in run_node:
        result = run_node(
            ...,
            preprocessor=extract_system_output,
        )

    """

    def __call__(self, system_outputs: list[Any]) -> list[Any]: ...


def exact_match_metric(ground_truth: list[Any], outputs: list[Any]) -> float:
    """Case-insensitive exact-match accuracy."""
    if len(ground_truth) != len(outputs):
        raise ValueError("Ground truth and outputs must have same length")
    correct = sum(
        1
        for gt, out in zip(ground_truth, outputs)
        if str(gt).strip().lower() == str(out).strip().lower()
    )
    return correct / len(ground_truth) if ground_truth else 0.0


class MetricError(Exception):
    """Raised when the metric function fails to evaluate outputs."""

    pass


class AdapterError(Exception):
    """Raised when the adapter fails to generate outputs."""

    pass


@dataclass
class TestEvaluationResult:
    """Result from evaluating a prompt on test dataset."""

    system_prompt: str
    test_metric_score: float
    num_test_records: int
    test_outputs: list[Any]


def evaluate(
    system_outputs: list[Any],
    ground_truth: list[Any],
    metric: Callable[[list[Any], list[Any]], float],
    preprocessor: Callable[[list[Any]], list[Any]] | None = None,
) -> float:
    """Evaluate system outputs against ground truth using the metric function.

    Parameters
    ----------
    system_outputs
        List of outputs from the system.
    ground_truth
        List of expected outputs.
    metric
        Callable that computes a score: Callable[[list, list], float]
    preprocessor
        Optional callable applied to system_outputs before the metric.
        Use to unwrap Pydantic models, extract fields, etc.

    Returns
    -------
    float
        Metric score.

    Raises
    ------
    MetricError
        If the metric function fails to compute the score.
    """
    if preprocessor is not None:
        system_outputs = preprocessor(system_outputs)
    try:
        return metric(ground_truth, system_outputs)
    except Exception as e:
        raise MetricError(
            f"Metric evaluation failed. Ground truth: {len(ground_truth)} items, "
            f"system outputs: {len(system_outputs)} items. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e


def evaluate_on_test_set(
    best_system_prompt: str,
    test_records: list[dict[str, Any]],
    test_ground_truth: list[Any],
    metric: Callable[[list[Any], list[Any]], float],
    adapter: LLMAdapter,
) -> TestEvaluationResult:
    """Evaluate the best prompt on a test dataset.

    Parameters
    ----------
    best_system_prompt
        The optimized system prompt to evaluate.
    test_records
        Test dataset records.
    test_ground_truth
        Ground truth labels for test set.
    metric
        Evaluation metric callable.
    adapter
        Task LLM adapter to generate outputs.

    Returns
    -------
    TestEvaluationResult
        Result containing test metric score and outputs.

    Raises
    ------
    AdapterError
        If the adapter fails to generate test outputs.
    MetricError
        If the metric function fails to compute the score.
    """
    # Run adapter on test set
    try:
        test_outputs, _ = adapter(best_system_prompt, test_records)
    except Exception as e:
        raise AdapterError(
            f"Adapter failed to generate outputs for test set ({len(test_records)} records). "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e

    # Evaluate test outputs
    try:
        test_score = metric(test_ground_truth, test_outputs)
    except Exception as e:
        raise MetricError(
            f"Metric evaluation failed on test set. "
            f"Ground truth: {len(test_ground_truth)} items, "
            f"outputs: {len(test_outputs)} items. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e

    return TestEvaluationResult(
        system_prompt=best_system_prompt,
        test_metric_score=test_score,
        num_test_records=len(test_records),
        test_outputs=test_outputs,
    )
