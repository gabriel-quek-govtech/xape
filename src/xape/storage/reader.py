"""Load persisted run artifacts from disk."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from xape.storage.schema import NodeResult, PhaseDetail


def load_nodes(run_id: str, runs_dir: str | Path = "runs") -> list[NodeResult]:
    """Load all persisted NodeResult objects for a run, in creation order.

    Parameters
    ----------
    run_id
        Run identifier used to locate runs_dir/run_id/node_*.json files.
    runs_dir
        Root directory for run artifacts.

    Returns
    -------
    list[NodeResult]
        Nodes sorted by numeric node_id when possible, otherwise alphabetically.
        Returns an empty list if the run directory does not exist.
    """
    run_dir = Path(runs_dir) / run_id
    if not run_dir.is_dir():
        return []

    def _sort_key(p: Path) -> tuple[int, ...]:
        parts = p.stem.split("_")[1:]  # strip "node" prefix
        try:
            return tuple(int(x) for x in parts)
        except ValueError:
            return (999999999,)

    node_files = sorted(
        (f for f in run_dir.glob("node_*.json") if f.is_file()),
        key=_sort_key,
    )

    nodes: list[NodeResult] = []
    for f in node_files:
        data: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))
        raw_phase_details: dict[str, Any] = data.get("phase_details", {})
        phase_details = {
            name: PhaseDetail(
                duration_seconds=entry["duration_seconds"],
                cost_usd=entry["cost_usd"],
            )
            for name, entry in raw_phase_details.items()
        }
        nodes.append(
            NodeResult(
                node_id=data["node_id"],
                parent_id=data.get("parent_id"),
                depth=data["depth"],
                system_prompt=data["system_prompt"],
                performance=data["performance"],
                cost_usd=data["cost_usd"],
                timestamp=datetime.fromisoformat(data["timestamp"]),
                systemic_issues=data.get("systemic_issues"),
                case_level_error_analysis=data.get("case_level_error_analysis"),
                explanations=data.get("explanations"),
                updated_system_prompts=data.get("updated_system_prompts", []),
                failed_phase=data.get("failed_phase"),
                failure_reason=data.get("failure_reason"),
                phase_details=phase_details,
            )
        )

    return nodes
