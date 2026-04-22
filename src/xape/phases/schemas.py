"""Pydantic models for validating LLM response structures."""

from pydantic import BaseModel, Field


class AnalyzeResponse(BaseModel):
    """Validated response structure from optimizer.analyze() (Phase 3)."""

    systemic_issues: str = Field(
        ..., description="High-level patterns identifying systemic errors"
    )
    case_level_error_analysis: str | None = Field(
        None, description="Per-case error analysis (optional)"
    )


class EnhanceResponse(BaseModel):
    """Validated response structure from optimizer.enhance() (Phase 4)."""

    explanations: str = Field(
        ..., description="Concatenated explanations of enhancement strategies"
    )
    updated_system_prompts: list[str] = Field(
        ..., description="List of improved system prompt candidates"
    )
