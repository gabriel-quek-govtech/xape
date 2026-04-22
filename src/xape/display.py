"""Terminal display utilities for xape optimization results."""

import difflib
from pathlib import Path
from typing import Any

from xape.storage.reader import load_nodes
from xape.storage.schema import NodeResult

_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RESET = "\033[0m"
_SEP = "━" * 60


def render_results(result: dict[str, Any], runs_dir: str | Path = "runs") -> str:
    """Render optimization results as a human-readable terminal string.

    Sections: run summary, search tree, prompt diff, saved-path footer.
    Includes ANSI color codes — renders correctly in terminals and Jupyter.

    Parameters
    ----------
    result
        Result dict as returned by optimize() or built manually.
        Required keys: run_id, initial_prompt, best_prompt.
        Optional keys: dataset, preset, config, train, test, failed_branches.
    runs_dir
        Root directory for run artifacts; used to load per-node JSON files
        for the tree section.

    Returns
    -------
    str
        Formatted display string.
    """
    run_id: str = result.get("run_id", "")
    nodes = load_nodes(run_id, runs_dir) if run_id else []
    initial_prompt: str = result.get("initial_prompt", "")
    best_prompt: str = result.get("best_prompt", "")

    parts = [_render_summary(result)]

    if nodes:
        parts.append(_render_tree_section(nodes, best_prompt))

    if initial_prompt and best_prompt:
        budget_exhausted: bool = result.get("budget_exhausted", False)
        parts.append(_render_diff_section(initial_prompt, best_prompt, budget_exhausted))

    parts.append(_render_footer(run_id, runs_dir))

    return "\n".join(parts)


def _render_summary(result: dict[str, Any]) -> str:
    run_id = result.get("run_id", "")
    lines: list[str] = [
        _SEP,
        f"  {_BOLD}xape{_RESET}  ·  {run_id}",
        _SEP,
        "",
    ]

    if dataset := result.get("dataset"):
        lines.append(f"  Dataset   {dataset}")

    preset = result.get("preset", "")
    cfg: dict[str, Any] = result.get("config", {})
    if preset:
        lines.append(f"  Preset    {preset}")
    if cfg:
        parts = []
        if cfg.get("max_depth") is not None:
            parts.append(f"depth={cfg['max_depth']}")
        if cfg.get("max_nodes") is not None:
            parts.append(f"nodes={cfg['max_nodes']}")
        if cfg.get("budget") is not None:
            bv = cfg["budget"]
            budget_str = f"${bv:.2f}" if bv >= 0.01 else f"${bv:.4f}"
            parts.append(f"budget={budget_str}")
        if cfg.get("n_tolerance") is not None:
            parts.append(f"n_tol={cfg['n_tolerance']}")
        if cfg.get("max_branching_factor") is not None:
            parts.append(f"branch={cfg['max_branching_factor']}")
        if parts:
            lines.append(f"  Config    {_DIM}{'  '.join(parts)}{_RESET}")

    lines.append("")

    train: dict[str, Any] = result.get("train", {})
    if train:
        best_score = train.get("best_metric_score", 0.0)
        initial_score = train.get("initial_metric_score")
        n = train.get("records_count", 0)
        cost = train.get("total_cost_usd", 0.0)
        if initial_score is not None and initial_score != best_score:
            score_str = f"{_DIM}{initial_score:.3f}{_RESET} → {_BOLD}{best_score:.3f}{_RESET}"
        else:
            score_str = f"{_BOLD}{best_score:.3f}{_RESET}"
        lines.append(f"  Train     {score_str}  ·  {n} records  ·  ${cost:.4f}")

    test: dict[str, Any] = result.get("test", {})
    if test and test.get("records_count", 0) > 0:
        best_score = test.get("metric_score", 0.0)
        initial_score = test.get("initial_metric_score")
        n = test.get("records_count", 0)
        if initial_score is not None and initial_score != best_score:
            score_str = f"{_DIM}{initial_score:.3f}{_RESET} → {_BOLD}{best_score:.3f}{_RESET}"
        else:
            score_str = f"{_BOLD}{best_score:.3f}{_RESET}"
        lines.append(f"  Test      {score_str}  ·  {n} records")

    failed: list[Any] = result.get("failed_branches", [])
    if failed:
        lines.append("")
        lines.append(
            f"  {_YELLOW}Warning: {len(failed)} branch(es) failed during search{_RESET}"
        )

    return "\n".join(lines)


def _render_tree_section(nodes: list[NodeResult], best_prompt: str) -> str:
    lines: list[str] = [
        "",
        _SEP,
        "  Search Tree",
        _SEP,
        "",
    ]

    children_map: dict[str | None, list[NodeResult]] = {}
    for node in nodes:
        children_map.setdefault(node.parent_id, []).append(node)
    for key in children_map:
        children_map[key].sort(key=lambda n: _node_sort_key(n.node_id))

    roots = children_map.get(None, [])
    for i, root in enumerate(roots):
        lines.extend(
            _render_node_lines(
                root,
                children_map,
                best_prompt,
                prefix="",
                is_last=(i == len(roots) - 1),
                is_root=True,
            )
        )

    return "\n".join(lines)


def _node_sort_key(node_id: str) -> tuple[int, ...]:
    parts = node_id.split("_")[1:]  # strip "node" prefix
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return (999999999,)


def _render_node_lines(
    node: NodeResult,
    children_map: dict[str | None, list[NodeResult]],
    best_prompt: str,
    prefix: str,
    is_last: bool,
    is_root: bool = False,
) -> list[str]:
    if is_root:
        connector = ""
        child_prefix = ""
    elif is_last:
        connector = "└── "
        child_prefix = prefix + "    "
    else:
        connector = "├── "
        child_prefix = prefix + "│   "

    is_best = node.system_prompt == best_prompt
    is_failed = node.failed_phase is not None

    score = f"{node.performance:.3f}"
    cost = f"${node.cost_usd:.4f}"

    if is_best and not is_failed:
        color, reset = _GREEN + _BOLD, _RESET
        marker = "  ★ best"
    elif is_failed:
        color, reset = _RED, _RESET
        marker = f"  [failed: phase {node.failed_phase}]"
    else:
        color, reset = "", ""
        marker = ""

    label = f"{node.node_id}  {score}  {cost}{marker}"
    lines = [f"  {prefix}{connector}{color}{label}{reset}"]

    children = children_map.get(node.node_id, [])
    for i, child in enumerate(children):
        lines.extend(
            _render_node_lines(
                child,
                children_map,
                best_prompt,
                child_prefix,
                is_last=(i == len(children) - 1),
            )
        )

    return lines


def _render_diff_section(initial: str, best: str, budget_exhausted: bool = False) -> str:
    lines: list[str] = [
        "",
        _SEP,
        f"  Prompt Changes  {_DIM}(initial → best){_RESET}",
        _SEP,
        "",
    ]

    if initial == best:
        if budget_exhausted:
            msg = "budget exhausted before a better prompt was found"
        else:
            msg = "no change — initial prompt is already optimal"
        lines.append(f"  {_DIM}({msg}){_RESET}")
        return "\n".join(lines)

    diff = list(
        difflib.unified_diff(
            initial.splitlines(),
            best.splitlines(),
            fromfile="initial",
            tofile="best",
            lineterm="",
        )
    )

    for line in diff:
        if line.startswith("---") or line.startswith("+++"):
            lines.append(f"  {_DIM}{line}{_RESET}")
        elif line.startswith("@@"):
            lines.append(f"  {_CYAN}{line}{_RESET}")
        elif line.startswith("+"):
            lines.append(f"  {_GREEN}{line}{_RESET}")
        elif line.startswith("-"):
            lines.append(f"  {_RED}{line}{_RESET}")
        else:
            lines.append(f"  {line}")

    return "\n".join(lines)


def _render_footer(run_id: str, runs_dir: str | Path) -> str:
    path = Path(runs_dir) / run_id if run_id else Path(runs_dir)
    return "\n".join(
        [
            "",
            _SEP,
            f"  Saved to {_BOLD}{path}/{_RESET}",
            _SEP,
        ]
    )
