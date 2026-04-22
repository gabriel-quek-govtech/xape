"""Phase 3: Error analysis via the optimizer LLM."""

from collections.abc import Callable
from typing import Any

from xape.optimizers.openai import OptimizerLLM, OptimizerUsage
from xape.phases.schemas import AnalyzeResponse


class AnalyzerError(Exception):
    """Raised when the optimizer fails to analyze errors."""

    pass


def analyze(
    records: list[dict[str, Any]],
    optimizer: OptimizerLLM,
    error_detector: Callable[[Any, Any], bool] | None = None,
) -> tuple[AnalyzeResponse, OptimizerUsage]:
    """Phase 3: Analyze errors and identify systemic issues.

    Parameters
    ----------
    records
        List of dicts, each with 'input', 'output', 'label' keys.
    optimizer
        The optimizer LLM instance to call for analysis.
        Case-level analysis is determined by optimizer.search_config.case_level_analysis.
    error_detector
        Optional callable to detect errors: Callable[[output, label], bool].
        If None, defaults to `output != label`.

    Returns
    -------
    tuple[AnalyzeResponse, OptimizerUsage]
        (analyze_response, usage) where analyze_response contains systemic_issues (str)
        and case_level_error_analysis (str | None), and usage is OptimizerUsage.

    Raises
    ------
    AnalyzerError
        If the optimizer fails to analyze the records or returns invalid structure.
    """
    try:
        analyze_response, usage = optimizer.analyze(
            records=records, error_detector=error_detector
        )
    except Exception as e:
        raise AnalyzerError(
            f"Optimizer failed to analyze {len(records)} record(s). "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e

    return analyze_response, usage
