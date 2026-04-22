"""Phase 4: Prompt enhancement via the optimizer LLM."""

from xape.optimizers.openai import OptimizerLLM, OptimizerUsage
from xape.phases.schemas import EnhanceResponse


class EnhancerError(Exception):
    """Raised when the optimizer fails to enhance prompts."""

    pass


def enhance(
    system_prompt: str,
    systemic_issues: str,
    case_level_error_analysis: str | None,
    optimizer: OptimizerLLM,
) -> tuple[EnhanceResponse, OptimizerUsage]:
    """Phase 4: Generate improved prompt candidates.

    Parameters
    ----------
    system_prompt
        The current system prompt being tested.
    systemic_issues
        From Phase 3: high-level error patterns.
    case_level_error_analysis
        From Phase 3: per-case analysis (optional, may be None).
    optimizer
        The optimizer LLM instance to call for enhancement.

    Returns
    -------
    tuple
        (enhancement_dict, usage) where enhancement_dict contains 'explanations' (str)
        and 'updated_system_prompts' (list[str]), and usage is OptimizerUsage.

    Raises
    ------
    EnhancerError
        If the optimizer fails to generate enhanced prompts or returns invalid structure.
    """
    try:
        enhance_response, usage = optimizer.enhance(
            system_prompt=system_prompt,
            systemic_issues=systemic_issues,
            case_level_error_analysis=case_level_error_analysis,
        )
    except Exception as e:
        raise EnhancerError(
            f"Optimizer failed to enhance prompt. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e

    return enhance_response, usage
