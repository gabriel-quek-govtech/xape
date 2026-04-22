from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class PhaseDetail:
    duration_seconds: float
    cost_usd: float


@dataclass(frozen=True)
class NodeResult:
    node_id: str
    parent_id: str | None
    depth: int
    system_prompt: str
    performance: float
    cost_usd: float
    timestamp: datetime
    systemic_issues: str | None = None
    case_level_error_analysis: str | None = None
    explanations: str | None = None
    updated_system_prompts: list[str] = field(default_factory=list)
    failed_phase: int | None = None
    failure_reason: str | None = None
    phase_details: dict[str, PhaseDetail] = field(default_factory=dict)
