"""Top-level Python API for xape."""

import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from xape.adapters.base import LLMAdapter
from xape.adapters.openai import DefaultAdapter
from xape.config import presets as _presets_module
from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig
from xape.data.loader import load
from xape.data.splitter import split
from xape.optimizers.openai import OptimizerLLM
from xape.phases.evaluator import evaluate_on_test_set, exact_match_metric
from xape.storage.reader import load_nodes
from xape.storage.writer import validate_runs_dir, write_results
from xape.tree.progress import ProgressEvent  # noqa: F401
from xape.tree.search import search

_PRESET_MAP = {
    "basic": _presets_module.basic,
    "standard": _presets_module.standard,
    "complete": _presets_module.complete,
}


def optimize(
    *,
    dataset: str | Path | None = None,
    train_dataset: str | Path | None = None,
    test_dataset: str | Path | None = None,
    test_ratio: float = 0.2,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    preset: str = "standard",
    max_depth: int | None = None,
    max_nodes: int | None = None,
    budget: float | None = None,
    n_tolerance: int | None = None,
    max_branching_factor: int | None = None,
    case_level_analysis: bool | None = None,
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    base_url: str | None = None,
    max_errors_per_analysis: int = 1000,
    batch_size: int = 100,
    seed: int | None = None,
    output_model: type[BaseModel] | None = None,
    adapter: LLMAdapter | None = None,
    metric: Callable[[list[Any], list[Any]], float] | None = None,
    error_detector: Callable[[Any, Any], bool] | None = None,
    preprocessor: Callable[[list[Any]], list[Any]] | None = None,
    runs_dir: str | Path = "runs",
    on_progress: Callable[[ProgressEvent], None] | None = None,
) -> dict[str, Any]:
    """Run prompt optimization and return a result dict.

    Parameters
    ----------
    dataset:
        Path to a single CSV or JSON file to split into train/test.
        Mutually exclusive with train_dataset/test_dataset.
    train_dataset:
        Path to a pre-split train dataset. Requires test_dataset.
        Mutually exclusive with dataset.
    test_dataset:
        Path to a pre-split test dataset. Required with train_dataset.
    test_ratio:
        Fraction of dataset allocated to test when using dataset. Default 0.2.
    prompt:
        Initial system prompt string. Mutually exclusive with prompt_file.
    prompt_file:
        Path to a file containing the initial system prompt.
        Mutually exclusive with prompt.
    preset:
        Named configuration preset: "basic", "standard", or "complete".
    max_depth:
        Override preset: maximum tree depth.
    max_nodes:
        Override preset: maximum nodes to explore.
    budget:
        Override preset: maximum spend in USD.
    n_tolerance:
        Override preset: non-improving nodes before pruning.
    max_branching_factor:
        Override preset: maximum children per node.
    case_level_analysis:
        Override preset: enable per-case error analysis.
    model:
        OpenAI model name for both task LLM and optimizer. Default gpt-4o-mini.
        Ignored when adapter is provided (optimizer still uses this model).
    api_key:
        OpenAI API key. Falls back to OPENAI_API_KEY env var if None.
    base_url:
        OpenAI API base URL. Falls back to OPENAI_BASE_URL env var if None.
    max_errors_per_analysis:
        Cap on error records sent to Phase 3. Default 1000.
    batch_size:
        Records per batch in Phase 3 case-level analysis. Default 100.
    seed:
        Random seed for reproducible sampling and splitting.
    output_model:
        Pydantic model for OpenAI structured outputs via DefaultAdapter.
        Ignored when adapter is provided.
    adapter:
        Custom LLMAdapter. When provided, output_model, model, api_key, and
        base_url are not used for the task LLM, but api_key and model are
        still used for the optimizer.
    metric:
        Callable (ground_truth, outputs) -> float. Defaults to case-insensitive
        exact-match accuracy.
    error_detector:
        Callable (output, label) -> bool. Defaults to output != label.
    preprocessor:
        Callable list[Any] -> list[Any] applied to adapter outputs before
        metric evaluation.
    runs_dir:
        Directory for per-node JSON artifacts. Default "runs".
    on_progress:
        Optional callback receiving a ``ProgressEvent`` for each run-level and
        node-level progress update. Pass ``make_progress_printer()`` for
        human-readable stderr output.

    Returns
    -------
    dict[str, Any]
        Run summary with keys: run_id, dataset, initial_prompt, best_prompt,
        preset, config, train, test, and optionally failed_branches.

    Raises
    ------
    ValueError
        Invalid argument combination, unknown preset, or missing API key.
    FileNotFoundError
        Dataset or prompt file not found.
    """
    # --- Validate dataset args ---
    if dataset is not None and (
        train_dataset is not None or test_dataset is not None
    ):
        raise ValueError(
            "dataset and train_dataset/test_dataset are mutually exclusive"
        )
    if dataset is None and train_dataset is None:
        raise ValueError("Either dataset or train_dataset must be provided")

    # --- Validate prompt args ---
    if prompt is not None and prompt_file is not None:
        raise ValueError("prompt and prompt_file are mutually exclusive")

    # --- Validate preset ---
    if preset not in _PRESET_MAP:
        raise ValueError(
            f"Unknown preset {preset!r}; expected one of {list(_PRESET_MAP)}"
        )

    # --- Load datasets ---
    if dataset is not None:
        records = load(dataset)
        dataset_label = str(dataset)
        record_id_to_idx = {id(r): i for i, r in enumerate(records)}
        train_records, test_records = split(
            records, test_ratio=test_ratio, seed=seed
        )
        test_filename = str(dataset)
        test_indices: list[int] = [record_id_to_idx[id(r)] for r in test_records]
    else:
        if test_dataset is None:
            raise ValueError(
                "test_dataset is required when train_dataset is provided"
            )
        assert train_dataset is not None  # guaranteed by check at line 148-149
        train_records = load(train_dataset)
        test_records = load(test_dataset)
        dataset_label = f"{train_dataset} / {test_dataset}"
        test_filename = str(test_dataset)
        test_indices = []

    test_ground_truth = [r["label"] for r in test_records]

    # --- Load prompt ---
    if prompt is not None:
        system_prompt = prompt
    elif prompt_file is not None:
        system_prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
    else:
        raise ValueError("Either prompt or prompt_file must be provided")

    # --- Build config ---
    base_preset = _PRESET_MAP[preset]
    config = Config(
        max_depth=max_depth if max_depth is not None else base_preset.max_depth,
        max_nodes=max_nodes if max_nodes is not None else base_preset.max_nodes,
        budget=budget if budget is not None else base_preset.budget,
        n_tolerance=n_tolerance
        if n_tolerance is not None
        else base_preset.n_tolerance,
        max_branching_factor=(
            max_branching_factor
            if max_branching_factor is not None
            else base_preset.max_branching_factor
        ),
        case_level_analysis=(
            case_level_analysis
            if case_level_analysis is not None
            else base_preset.case_level_analysis
        ),
    )

    # --- Resolve API key and base URL (always needed for optimizer) ---
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise ValueError("No API key provided and OPENAI_API_KEY env var not set")
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
    if not resolved_base_url:
        raise ValueError("No base URL provided and OPENAI_BASE_URL env var not set")

    # --- Build optimizer and adapter ---
    optimizer_config = OptimizerConfig(
        model=model,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        max_errors_per_analysis=max_errors_per_analysis,
        batch_size=batch_size,
        seed=seed,
    )
    resolved_adapter: LLMAdapter = (
        adapter
        if adapter is not None
        else DefaultAdapter(
            optimizer_config=optimizer_config,
            config=config,
            output_model=output_model,
        )
    )
    optimizer = OptimizerLLM(
        optimizer_config=optimizer_config, search_config=config
    )
    resolved_metric = metric if metric is not None else exact_match_metric

    # --- Validate runs dir ---
    runs_dir_path = Path(runs_dir)
    validate_runs_dir(runs_dir_path)

    run_id = str(uuid.uuid4())[:8]

    if on_progress is not None:
        on_progress(
            ProgressEvent(
                event_type="run_start",
                preset=preset,
                dataset=dataset_label,
                train_count=len(train_records),
                test_count=len(test_records),
                model=model,
                budget=config.budget,
                run_id=run_id,
            )
        )

    best_prompt, best_node, total_cost_usd, failed_branches, budget_exhausted = search(
        initial_system_prompt=system_prompt,
        train_records=train_records,
        metric=resolved_metric,
        adapter=resolved_adapter,
        optimizer=optimizer,
        config=config,
        run_id=run_id,
        runs_dir=runs_dir_path,
        error_detector=error_detector,
        preprocessor=preprocessor,
        on_progress=on_progress,
    )

    if on_progress is not None:
        if budget_exhausted:
            on_progress(
                ProgressEvent(
                    event_type="warning",
                    message="budget limit reached; search stopped early.",
                )
            )
        for parent_id, error_msg in failed_branches:
            on_progress(
                ProgressEvent(
                    event_type="warning",
                    message=f"{parent_id}: {error_msg[:100]}",
                )
            )
        on_progress(ProgressEvent(event_type="evaluating_test"))

    if system_prompt != best_prompt:
        initial_test_result = evaluate_on_test_set(
            best_system_prompt=system_prompt,
            test_records=test_records,
            test_ground_truth=test_ground_truth,
            metric=resolved_metric,
            adapter=resolved_adapter,
        )
    test_result = evaluate_on_test_set(
        best_system_prompt=best_prompt,
        test_records=test_records,
        test_ground_truth=test_ground_truth,
        metric=resolved_metric,
        adapter=resolved_adapter,
    )
    if system_prompt == best_prompt:
        initial_test_result = test_result

    run_nodes = load_nodes(run_id, runs_dir_path)
    root_node = next((n for n in run_nodes if n.node_id == "node_0"), None)

    result: dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset_label,
        "initial_prompt": system_prompt,
        "best_prompt": best_prompt,
        "preset": preset,
        "config": {
            "max_depth": config.max_depth,
            "max_nodes": config.max_nodes,
            "budget": config.budget,
            "n_tolerance": config.n_tolerance,
            "max_branching_factor": config.max_branching_factor,
            "case_level_analysis": config.case_level_analysis,
        },
        "train": {
            "records_count": len(train_records),
            "initial_metric_score": root_node.performance if root_node else None,
            "best_metric_score": best_node.performance if best_node else 0.0,
            "total_cost_usd": total_cost_usd,
        },
        "test": {
            "filename": test_filename,
            "indices": test_indices,
            "records_count": test_result.num_test_records,
            "initial_metric_score": initial_test_result.test_metric_score,
            "metric_score": test_result.test_metric_score,
        },
    }

    if budget_exhausted:
        result["budget_exhausted"] = True

    if failed_branches:
        result["failed_branches"] = [
            {"parent_node_id": pid, "error": err}
            for pid, err in failed_branches
        ]

    write_results(result, run_id=run_id, runs_dir=runs_dir_path)

    return result
