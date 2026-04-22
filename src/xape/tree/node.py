"""Node orchestration: run all 4 phases and collect results."""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from xape.adapters.base import LLMAdapter
from xape.cost.tracker import CostTracker
from xape.optimizers.openai import OptimizerLLM
from xape.phases.analyzer import analyze
from xape.phases.enhancer import enhance
from xape.phases.evaluator import evaluate
from xape.phases.runner import run
from xape.storage.schema import NodeResult, PhaseDetail
from xape.storage.writer import write
from xape.tree.progress import ProgressEvent


def _emit(
    on_progress: Callable[[ProgressEvent], None] | None,
    event: ProgressEvent,
) -> None:
    if on_progress is not None:
        on_progress(event)


def _to_analyzer_output(output: Any) -> Any:
    """Serialize a Pydantic model instance to a plain Python object.

    Single-field models are unwrapped to their value (e.g. `Output(label=1)` → `1`).
    Multi-field models are converted to dict. Non-Pydantic values pass through.

    Parameters
    ----------
    output
        The output value, possibly a Pydantic model instance.

    Returns
    -------
    Any
        The serialized output value.
    """
    if not hasattr(output, "model_dump"):
        return output
    d = output.model_dump()
    if len(d) == 1:
        return next(iter(d.values()))
    return d


def run_node(
    system_prompt: str,
    records: list[dict[str, Any]],
    metric: Callable[[list[Any], list[Any]], float],
    adapter: LLMAdapter,
    optimizer: OptimizerLLM,
    node_id: str,
    parent_id: str | None,
    depth: int,
    task_model: str | None = None,
    run_id: str = "",
    runs_dir: Path | str = Path("runs"),
    error_detector: Callable[[Any, Any], bool] | None = None,
    preprocessor: Callable[[list[Any]], list[Any]] | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
) -> NodeResult:
    """Run all 4 phases on a single node and return the result.

    Parameters
    ----------
    system_prompt
        The system prompt template being evaluated.
    records
        Training records, each with 'input', 'label', and optional keys.
    metric
        Evaluator callable: ``(ground_truth, outputs) -> float``.
    adapter
        Task LLM adapter.
    optimizer
        Optimizer LLM instance.
    node_id
        Unique identifier for this node.
    parent_id
        Identifier of parent node, or None for root.
    depth
        Depth of this node in the tree.
    task_model
        Model name for cost tracking. If None, derived from ``adapter.model``.
        Must be supplied explicitly when using a custom adapter that does not
        expose a ``model`` attribute.
    run_id
        Run identifier for persistence (required, pre-validated).
    runs_dir
        Directory to persist results to (required, pre-validated).
    error_detector
        Optional callable to detect errors: Callable[[output, label], bool].
        If None, defaults to `output != label`.
    preprocessor
        Optional callable applied to adapter outputs before metric evaluation.
        Useful when the adapter returns complex types (Pydantic models, nested
        dicts, etc.). Signature: Callable[[list[Any]], list[Any]].

    Returns
    -------
    NodeResult
        Complete result with performance, error analysis, and candidate prompts.
        May be partial if Phase 3 or 4 fails, with failed_phase set accordingly.
    """
    # Extract ground truth from records
    ground_truth = [r["label"] for r in records]

    # Resolve task_model for cost tracking
    if task_model is None:
        if not hasattr(adapter, "model"):
            raise ValueError(
                "task_model must be provided when using a custom adapter. "
                "Either add a `model` attribute to your adapter or pass "
                "task_model= to run_node()."
            )
        task_model = adapter.model

    # Initialize cost tracker and phase details accumulator
    tracker = CostTracker()
    phase_details: dict[str, PhaseDetail] = {}

    _emit(on_progress, ProgressEvent(event_type="node_start", node_id=node_id, depth=depth))

    # Phase 1: Run task LLM
    t0 = time.monotonic()
    cost_before = tracker.total_cost_usd
    system_outputs, phase1_usage = run(adapter, system_prompt, records)
    tracker.add_cost(tracker.compute_cost(
        task_model,
        input_tokens=phase1_usage.input_tokens,
        output_tokens=phase1_usage.output_tokens,
    ))
    phase_details["run"] = PhaseDetail(
        duration_seconds=time.monotonic() - t0,
        cost_usd=tracker.total_cost_usd - cost_before,
    )
    _emit(on_progress, ProgressEvent(event_type="phase_complete", node_id=node_id, depth=depth, phase=1))

    # Phase 2: Evaluate (no LLM cost)
    t0 = time.monotonic()
    performance = evaluate(system_outputs, ground_truth, metric, preprocessor=preprocessor)
    phase_details["evaluate"] = PhaseDetail(
        duration_seconds=time.monotonic() - t0,
        cost_usd=0.0,
    )
    _emit(on_progress, ProgressEvent(event_type="phase_complete", node_id=node_id, depth=depth, phase=2, score=performance))

    # SAVE PARTIAL NODE HERE (after Phase 2 succeeds)
    partial_result = NodeResult(
        node_id=node_id,
        parent_id=parent_id,
        depth=depth,
        system_prompt=system_prompt,
        performance=performance,
        cost_usd=tracker.total_cost_usd,
        timestamp=datetime.now(),
        systemic_issues=None,
        case_level_error_analysis=None,
        explanations=None,
        updated_system_prompts=[],
        failed_phase=None,
        failure_reason=None,
        phase_details=dict(phase_details),
    )
    write(partial_result, run_id=run_id, runs_dir=runs_dir)

    # Phase 3: Analyze errors (can fail)
    try:
        t0 = time.monotonic()
        cost_before = tracker.total_cost_usd
        analysis_result, phase3_usage = analyze(
            records=[
                {
                    "input": r["input"],
                    "output": _to_analyzer_output(system_outputs[i]),
                    "label": r["label"],
                }
                for i, r in enumerate(records)
            ],
            optimizer=optimizer,
            error_detector=error_detector,
        )
        tracker.add_cost(tracker.compute_cost(
            optimizer.optimizer_config.model,
            input_tokens=phase3_usage.input_tokens,
            output_tokens=phase3_usage.output_tokens,
        ))
        phase_details["analyze"] = PhaseDetail(
            duration_seconds=time.monotonic() - t0,
            cost_usd=tracker.total_cost_usd - cost_before,
        )
        _emit(on_progress, ProgressEvent(event_type="phase_complete", node_id=node_id, depth=depth, phase=3))
    except Exception as e:
        _emit(on_progress, ProgressEvent(event_type="phase_failed", node_id=node_id, depth=depth, phase=3, error=f"{type(e).__name__}: {e}"))
        failed_result = NodeResult(
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            system_prompt=system_prompt,
            performance=performance,
            cost_usd=tracker.total_cost_usd,
            timestamp=datetime.now(),
            systemic_issues=None,
            case_level_error_analysis=None,
            explanations=None,
            updated_system_prompts=[],
            failed_phase=3,
            failure_reason=f"{type(e).__name__}: {str(e)[:100]}{'...' if len(str(e)) > 100 else ''}",
            phase_details=dict(phase_details),
        )
        write(failed_result, run_id=run_id, runs_dir=runs_dir)
        return failed_result

    # Phase 4: Enhance prompts (can fail)
    try:
        t0 = time.monotonic()
        cost_before = tracker.total_cost_usd
        enhancement_result, phase4_usage = enhance(
            system_prompt=system_prompt,
            systemic_issues=analysis_result.systemic_issues,
            case_level_error_analysis=analysis_result.case_level_error_analysis,
            optimizer=optimizer,
        )
        tracker.add_cost(tracker.compute_cost(
            optimizer.optimizer_config.model,
            input_tokens=phase4_usage.input_tokens,
            output_tokens=phase4_usage.output_tokens,
        ))
        phase_details["enhance"] = PhaseDetail(
            duration_seconds=time.monotonic() - t0,
            cost_usd=tracker.total_cost_usd - cost_before,
        )
        _emit(on_progress, ProgressEvent(event_type="phase_complete", node_id=node_id, depth=depth, phase=4, n_candidates=len(enhancement_result.updated_system_prompts)))
    except Exception as e:
        _emit(on_progress, ProgressEvent(event_type="phase_failed", node_id=node_id, depth=depth, phase=4, error=f"{type(e).__name__}: {e}"))
        failed_result = NodeResult(
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            system_prompt=system_prompt,
            performance=performance,
            cost_usd=tracker.total_cost_usd,
            timestamp=datetime.now(),
            systemic_issues=analysis_result.systemic_issues,
            case_level_error_analysis=analysis_result.case_level_error_analysis,
            explanations=None,
            updated_system_prompts=[],
            failed_phase=4,
            failure_reason=f"{type(e).__name__}: {str(e)[:100]}{'...' if len(str(e)) > 100 else ''}",
            phase_details=dict(phase_details),
        )
        write(failed_result, run_id=run_id, runs_dir=runs_dir)
        return failed_result

    # All phases succeeded
    result = NodeResult(
        node_id=node_id,
        parent_id=parent_id,
        depth=depth,
        system_prompt=system_prompt,
        performance=performance,
        systemic_issues=analysis_result.systemic_issues,
        case_level_error_analysis=analysis_result.case_level_error_analysis,
        explanations=enhancement_result.explanations,
        updated_system_prompts=enhancement_result.updated_system_prompts,
        cost_usd=tracker.total_cost_usd,
        timestamp=datetime.now(),
        failed_phase=None,
        failure_reason=None,
        phase_details=dict(phase_details),
    )

    write(result, run_id=run_id, runs_dir=runs_dir)
    return result
