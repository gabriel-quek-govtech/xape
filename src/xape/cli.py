"""Command-line interface for xape."""

import argparse
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from xape.adapters.openai import DefaultAdapter
from xape.api import optimize
from xape.config.base import Config
from xape.config.optimizer import OptimizerConfig
from xape.data.loader import load
from xape.display import render_results
from xape.phases.evaluator import (
    TestEvaluationResult,
    evaluate_on_test_set,
    exact_match_metric,
)
from xape.tree.progress import make_progress_printer


def _parse_bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes"):
        return True
    if v.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {v!r}")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Explainable Auto Prompt Engineer (xape)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  xape optimize --dataset data.csv --prompt "You are a helpful assistant." --preset standard
  xape optimize --dataset data.json --prompt-file prompt.txt --preset complete
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Optimize subcommand
    optimize_parser = subparsers.add_parser(
        "optimize", help="Optimize a system prompt"
    )
    dataset_group = optimize_parser.add_mutually_exclusive_group(required=True)
    dataset_group.add_argument(
        "--dataset",
        type=str,
        help="Path to dataset file (CSV or JSON); split according to --test-ratio",
    )
    dataset_group.add_argument(
        "--train-dataset",
        type=str,
        help="Path to pre-split train dataset file (CSV or JSON)",
    )
    optimize_parser.add_argument(
        "--test-dataset",
        type=str,
        help="Path to pre-split test dataset file (CSV or JSON); required with --train-dataset",
    )
    optimize_parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of dataset for test set when using --dataset (default: 0.2)",
    )
    optimize_parser.add_argument(
        "--prompt",
        type=str,
        help="Initial system prompt (string)",
    )
    optimize_parser.add_argument(
        "--prompt-file",
        type=str,
        help="Path to file containing the initial system prompt",
    )
    optimize_parser.add_argument(
        "--preset",
        choices=["basic", "standard", "complete"],
        default="standard",
        help="Configuration preset (default: standard)",
    )
    optimize_parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Override preset: maximum tree depth",
    )
    optimize_parser.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Override preset: maximum nodes to explore",
    )
    optimize_parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Override preset: maximum spend in USD",
    )
    optimize_parser.add_argument(
        "--n-tolerance",
        type=int,
        default=None,
        help="Override preset: number of non-improving nodes before pruning",
    )
    optimize_parser.add_argument(
        "--max-branching-factor",
        type=int,
        default=None,
        help="Override preset: maximum children per node",
    )
    optimize_parser.add_argument(
        "--case-level-analysis",
        type=_parse_bool,
        default=None,
        metavar="BOOL",
        help="Override preset: enable case-level error analysis (true/false)",
    )
    optimize_parser.add_argument(
        "--api-key",
        type=str,
        help="OpenAI API key (falls back to OPENAI_API_KEY env var)",
    )
    optimize_parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use (default: gpt-4o-mini)",
    )
    optimize_parser.add_argument(
        "--output",
        type=str,
        help="Path to write optimization results (JSON format)",
    )
    optimize_parser.add_argument(
        "--base-url",
        type=str,
        help="Custom OpenAI API endpoint (e.g., for Azure OpenAI)",
    )
    optimize_parser.add_argument(
        "--max-errors-per-analysis",
        type=int,
        default=1000,
        help="Maximum errors to include in Phase 3 analysis (default: 1000)",
    )
    optimize_parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for case-level error analysis (default: 100)",
    )
    optimize_parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducible error sampling",
    )
    optimize_parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory to store run artifacts (default: runs). Artifacts accumulate; delete old runs manually with: rm -rf runs/<run_id>",
    )
    optimize_parser.add_argument(
        "--plugin-file",
        type=str,
        default=None,
        help=(
            "Path to a Python file defining custom components. "
            "The file is executed directly — only use files you trust. "
            "Recognized names: metric, adapter, error_detector, "
            "preprocessor, output_model."
        ),
    )
    optimize_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity (default: WARNING)",
    )

    # Evaluate subcommand
    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Re-evaluate the best prompt from a previous run on its test set"
    )
    evaluate_parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to evaluate (directory name inside --runs-dir)",
    )
    evaluate_parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory containing run artifacts (default: runs)",
    )
    evaluate_parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use (default: gpt-4o-mini)",
    )
    evaluate_parser.add_argument(
        "--api-key",
        type=str,
        help="OpenAI API key (falls back to OPENAI_API_KEY env var)",
    )
    evaluate_parser.add_argument(
        "--base-url",
        type=str,
        help="Custom OpenAI API endpoint",
    )
    evaluate_parser.add_argument(
        "--plugin-file",
        type=str,
        default=None,
        help="Path to a Python file defining custom metric or adapter.",
    )
    evaluate_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity (default: WARNING)",
    )

    # Display subcommand
    display_parser = subparsers.add_parser(
        "display", help="Print the results of a previous run"
    )
    display_parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to display (directory name inside --runs-dir)",
    )
    display_parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory containing run artifacts (default: runs)",
    )
    display_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity (default: WARNING)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")

    if args.command == "optimize":
        _handle_optimize(args)
    elif args.command == "evaluate":
        _handle_evaluate(args)
    elif args.command == "display":
        _handle_display(args)


def _load_plugin(path: str) -> ModuleType:
    """Import a plugin file by path and return the module."""
    spec = importlib.util.spec_from_file_location("xape_plugin", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load plugin file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _handle_optimize(args: argparse.Namespace) -> None:
    """Handle the optimize subcommand."""
    plugin_kwargs: dict[str, Any] = {}
    if args.plugin_file:
        try:
            plugin = _load_plugin(args.plugin_file)
        except Exception as e:
            print(f"Error loading plugin file: {e}", file=sys.stderr)
            sys.exit(1)
        for name in ("metric", "adapter", "error_detector", "preprocessor", "output_model"):
            value = getattr(plugin, name, None)
            if value is not None:
                plugin_kwargs[name] = value

    try:
        result = optimize(
            dataset=args.dataset,
            train_dataset=args.train_dataset,
            test_dataset=args.test_dataset,
            test_ratio=args.test_ratio,
            prompt=args.prompt,
            prompt_file=args.prompt_file,
            preset=args.preset,
            max_depth=args.max_depth,
            max_nodes=args.max_nodes,
            budget=args.budget,
            n_tolerance=args.n_tolerance,
            max_branching_factor=args.max_branching_factor,
            case_level_analysis=args.case_level_analysis,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            max_errors_per_analysis=args.max_errors_per_analysis,
            batch_size=args.batch_size,
            seed=args.seed,
            runs_dir=args.runs_dir,
            on_progress=make_progress_printer(),
            **plugin_kwargs,
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

    print(render_results(result, args.runs_dir))

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print(f"Results written to {args.output}", file=sys.stderr)
        except IOError as e:
            print(f"Error writing output file: {e}", file=sys.stderr)
            sys.exit(1)


def _handle_evaluate(args: argparse.Namespace) -> None:
    """Handle the evaluate subcommand."""
    run_dir = Path(args.runs_dir) / args.run_id
    results_file = run_dir / "results.json"
    if not results_file.exists():
        print(f"Error: Run '{args.run_id}' not found in '{args.runs_dir}'", file=sys.stderr)
        sys.exit(1)

    with results_file.open(encoding="utf-8") as f:
        results = json.load(f)

    best_prompt: str = results["best_prompt"]
    test_info: dict[str, Any] = results["test"]
    data_file: str = test_info["filename"]
    indices: list[int] = test_info.get("indices", [])

    all_records = load(data_file)
    if indices:
        test_records = [all_records[i] for i in indices]
    else:
        test_records = all_records
    test_ground_truth = [r["label"] for r in test_records]

    plugin_kwargs: dict[str, Any] = {}
    if args.plugin_file:
        try:
            plugin = _load_plugin(args.plugin_file)
        except Exception as e:
            print(f"Error loading plugin file: {e}", file=sys.stderr)
            sys.exit(1)
        for name in ("metric", "adapter"):
            value = getattr(plugin, name, None)
            if value is not None:
                plugin_kwargs[name] = value

    metric = plugin_kwargs.get("metric", exact_match_metric)

    if "adapter" in plugin_kwargs:
        adapter = plugin_kwargs["adapter"]
    else:
        resolved_api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            print("Error: No API key provided and OPENAI_API_KEY env var not set", file=sys.stderr)
            sys.exit(1)
        optimizer_config = OptimizerConfig(
            model=args.model,
            api_key=resolved_api_key,
            base_url=args.base_url,
        )
        config = Config(
            max_depth=1,
            max_nodes=1,
            budget=1.0,
            n_tolerance=1,
            max_branching_factor=1,
            case_level_analysis=False,
        )
        adapter = DefaultAdapter(optimizer_config, config)

    try:
        eval_result: TestEvaluationResult = evaluate_on_test_set(
            best_system_prompt=best_prompt,
            test_records=test_records,
            test_ground_truth=test_ground_truth,
            metric=metric,
            adapter=adapter,
        )
    except Exception as e:
        print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Test metric score : {eval_result.test_metric_score:.4f}")
    print(f"Records evaluated : {eval_result.num_test_records}")


def _handle_display(args: argparse.Namespace) -> None:
    """Handle the display subcommand."""
    run_dir = Path(args.runs_dir) / args.run_id
    results_file = run_dir / "results.json"
    if not results_file.exists():
        print(f"Error: Run '{args.run_id}' not found in '{args.runs_dir}'", file=sys.stderr)
        sys.exit(1)
    with results_file.open(encoding="utf-8") as f:
        result = json.load(f)
    print(render_results(result, args.runs_dir))


if __name__ == "__main__":
    main()
