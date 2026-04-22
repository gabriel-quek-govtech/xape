import json
from pathlib import Path
from typing import Any

from xape.storage.schema import NodeResult


class WriterError(Exception):
    """Raised when persisting NodeResult fails."""

    pass


def validate_runs_dir(runs_dir: Path | str) -> None:
    """Validate that runs_dir is usable for persistence.

    Parameters
    ----------
    runs_dir
        Directory where results will be persisted.

    Raises
    ------
    WriterError
        If runs_dir is invalid, not writable, or points to a file.
    """
    runs_path = Path(runs_dir)

    # Check if runs_dir exists as a file (not directory)
    if runs_path.exists() and runs_path.is_file():
        raise WriterError(
            f"runs_dir '{runs_dir}' exists as a file, not a directory"
        )

    # Try to create/access the directory to verify write permissions
    try:
        runs_path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise WriterError(
            f"Failed to create or access runs_dir '{runs_dir}'. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e


def write(result: NodeResult, *, run_id: str, runs_dir: Path | str = Path("runs")) -> Path:
    """Persist NodeResult to JSON file.

    Parameters
    ----------
    result
        NodeResult to persist.
    run_id
        Identifier for the run.
    runs_dir
        Directory to persist results to.

    Returns
    -------
    Path
        Path to the written file.

    Raises
    ------
    WriterError
        If persistence fails for any reason.
    """
    try:
        run_dir = Path(runs_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{result.node_id}.json"
        data = {
            "node_id": result.node_id,
            "parent_id": result.parent_id,
            "depth": result.depth,
            "system_prompt": result.system_prompt,
            "performance": result.performance,
            "systemic_issues": result.systemic_issues,
            "case_level_error_analysis": result.case_level_error_analysis,
            "explanations": result.explanations,
            "updated_system_prompts": result.updated_system_prompts,
            "cost_usd": result.cost_usd,
            "timestamp": result.timestamp.isoformat(),
            "failed_phase": result.failed_phase,
            "failure_reason": result.failure_reason,
            "phase_details": {
                name: {"duration_seconds": detail.duration_seconds, "cost_usd": detail.cost_usd}
                for name, detail in result.phase_details.items()
            },
        }
        path.write_text(json.dumps(data, indent=2))
        return path
    except WriterError:
        raise
    except Exception as e:
        raise WriterError(
            f"Failed to persist NodeResult to '{runs_dir}'. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e


def write_results(result: dict[str, Any], *, run_id: str, runs_dir: Path | str = Path("runs")) -> Path:
    """Persist the optimization result dict to results.json.

    Parameters
    ----------
    result
        Result dict as returned by optimize().
    run_id
        Run identifier.
    runs_dir
        Root directory for run artifacts.

    Returns
    -------
    Path
        Path to the written file.

    Raises
    ------
    WriterError
        If writing fails.
    """
    try:
        run_dir = Path(runs_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "results.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return path
    except Exception as e:
        raise WriterError(
            f"Failed to persist results to '{runs_dir}/{run_id}/results.json'. "
            f"Cause: {type(e).__name__}: {str(e)}"
        ) from e
