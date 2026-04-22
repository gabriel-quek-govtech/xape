"""DFS tree search with termination logic."""

import logging
from pathlib import Path
from typing import Any, Callable

from xape.adapters.base import LLMAdapter
from xape.config.base import Config
from xape.cost.tracker import BudgetExceededError, CostTracker
from xape.optimizers.openai import OptimizerLLM
from xape.storage.schema import NodeResult
from xape.tree.node import run_node
from xape.tree.progress import ProgressEvent

logger = logging.getLogger(__name__)


def search(
    initial_system_prompt: str,
    train_records: list[dict[str, Any]],
    metric: Callable[[list[Any], list[Any]], float],
    adapter: LLMAdapter,
    optimizer: OptimizerLLM,
    config: Config,
    task_model: str | None = None,
    run_id: str = "",
    runs_dir: Path | str = "",
    error_detector: Callable[[Any, Any], bool] | None = None,
    preprocessor: Callable[[list[Any]], list[Any]] | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
) -> tuple[str, NodeResult | None, float, list[tuple[str, str]], bool]:
    """Run DFS optimization and return the best prompt found.

    Performs depth-first search traversal of the prompt optimization tree,
    respecting termination conditions and returning the prompt from the
    best-performing node across the full tree.

    Parameters
    ----------
    initial_system_prompt
        The initial system prompt to optimize.
    train_records
        Training records for evaluation. Ground truth is extracted from the
        ``"label"`` key of each record.
    metric
        Evaluator callable.
    adapter
        Task LLM adapter.
    optimizer
        Optimizer LLM instance.
    config
        Search configuration with termination limits.
    task_model
        Model name for the task LLM (e.g., "gpt-4o-mini").
    run_id
        Run identifier for persistence (required, pre-validated).
    runs_dir
        Directory to persist results to (required, pre-validated).
    error_detector
        Optional callable to detect errors: Callable[[output, label], bool].
        If None, defaults to ``output != label``. Forwarded to every run_node() call.
    preprocessor
        Optional callable applied to adapter outputs before metric evaluation.
        Signature: Callable[[list[Any]], list[Any]]. Forwarded to every run_node() call.

    Returns
    -------
    tuple[str, NodeResult | None, float, list[tuple[str, str]], bool]
        A tuple of (best_system_prompt, best_node_result, total_cost_usd, failed_branches,
        budget_exhausted). best_node_result contains detailed information about the best node
        found, or None if no nodes were evaluated. total_cost_usd is the sum of all costs
        incurred during the search. failed_branches is a list of (parent_node_id, error_message)
        tuples for branches that failed during exploration. budget_exhausted is True if the
        search was halted by the budget limit.
    """
    best_node: NodeResult | None = None
    total_nodes_evaluated = 0
    recent_node_costs: list[float] = []
    failed_branches: list[tuple[str, str]] = []
    budget_exhausted = False
    cost_tracker = CostTracker(budget_usd=config.budget)

    def dfs(
        system_prompt: str,
        node_id: str,
        parent_id: str | None,
        depth: int,
        best_performance_at_parent: float | None,
        consecutive_no_improvement: int,
        is_root: bool = False,
    ) -> None:
        """Recursively traverse tree depth-first.

        Parameters
        ----------
        system_prompt
            System prompt for this node.
        node_id
            Node ID derived from ancestry (e.g. "node_0_1_2").
        parent_id
            Parent node ID.
        depth
            Current depth in tree.
        best_performance_at_parent
            Best performance seen at parent depth level.
        consecutive_no_improvement
            Count of consecutive levels without improvement on this path.
        is_root
            Whether this is the root node (errors will propagate).
        """
        nonlocal best_node, total_nodes_evaluated, recent_node_costs, failed_branches, budget_exhausted

        # Check termination: max_depth
        if depth > config.max_depth:
            return

        # Check termination: max_nodes
        if total_nodes_evaluated >= config.max_nodes:
            return

        # Check termination: budget — raises BudgetExceededError if projected cost exceeds budget.
        # When no nodes have run yet (first node), avg_estimated=0.0 so this check always passes;
        # the first node always executes regardless of budget. Enforcement kicks in from node 1
        # onward, using a rolling average of the last 5 node costs as the projection.
        avg_estimated = (
            sum(recent_node_costs) / len(recent_node_costs) if recent_node_costs else 0.0
        )
        cost_tracker.assert_can_afford(avg_estimated)

        # Run this node
        node = run_node(
            system_prompt=system_prompt,
            records=train_records,
            metric=metric,
            adapter=adapter,
            optimizer=optimizer,
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            task_model=task_model,
            run_id=run_id,
            runs_dir=runs_dir,
            error_detector=error_detector,
            preprocessor=preprocessor,
            on_progress=on_progress,
        )

        total_nodes_evaluated += 1
        cost_tracker.add_cost(node.cost_usd)

        # Track recent node costs (rolling window of last 5)
        recent_node_costs.append(node.cost_usd)
        if len(recent_node_costs) > 5:
            recent_node_costs.pop(0)

        # Track best node
        if best_node is None or node.performance > best_node.performance:
            best_node = node

        # Check termination: n_tolerance (no improvement for N levels)
        if best_performance_at_parent is not None:
            if node.performance <= best_performance_at_parent:
                consecutive_no_improvement += 1
            else:
                consecutive_no_improvement = 0

            if consecutive_no_improvement >= config.n_tolerance:
                return

        # Explore children (DFS)
        for child_index, child_prompt in enumerate(node.updated_system_prompts):
            # Check before exploring child
            if total_nodes_evaluated >= config.max_nodes:
                break

            child_node_id = f"{node_id}_{child_index}"
            try:
                dfs(
                    system_prompt=child_prompt,
                    node_id=child_node_id,
                    parent_id=node_id,
                    depth=depth + 1,
                    best_performance_at_parent=node.performance,
                    consecutive_no_improvement=consecutive_no_improvement,
                    is_root=False,
                )
            except KeyboardInterrupt:
                # Let user interrupt propagate
                raise
            except BudgetExceededError:
                # Budget exhausted — halt the entire search
                raise
            except Exception as e:
                # Log child branch failure and continue with other branches
                # (partial node was already persisted with failure info)
                logger.exception(
                    f"Child branch failed at parent {node_id}: {type(e).__name__}: {e}"
                )
                failed_branches.append((node_id, str(e)))

    # Start DFS from root (errors here will propagate)
    try:
        dfs(
            system_prompt=initial_system_prompt,
            node_id="node_0",
            parent_id=None,
            depth=0,
            best_performance_at_parent=None,
            consecutive_no_improvement=0,
            is_root=True,
        )
    except BudgetExceededError:
        budget_exhausted = True
        logger.info("Budget limit reached; returning best result found so far.")

    if best_node is None:
        return initial_system_prompt, None, cost_tracker.total_cost_usd, failed_branches, budget_exhausted

    return best_node.system_prompt, best_node, cost_tracker.total_cost_usd, failed_branches, budget_exhausted
