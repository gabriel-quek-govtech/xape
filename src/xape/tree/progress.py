"""Progress event types for optimization callbacks."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

_PHASE_NAMES = {1: "run", 2: "evaluate", 3: "analyze", 4: "enhance"}

EventType = Literal[
    "run_start",
    "warning",
    "evaluating_test",
    "node_start",
    "phase_complete",
    "phase_failed",
]


@dataclass
class ProgressEvent:
    """A single progress event emitted during optimization.

    Node-level events (``node_start``, ``phase_complete``, ``phase_failed``)
    populate ``node_id`` and ``depth``.  Run-level events (``run_start``,
    ``warning``, ``evaluating_test``) leave those fields at their defaults.

    Attributes
    ----------
    event_type
        One of ``"run_start"``, ``"warning"``, ``"evaluating_test"``,
        ``"node_start"``, ``"phase_complete"``, or ``"phase_failed"``.
    node_id
        Identifier of the node emitting this event. Empty string for run-level
        events.
    depth
        Depth of the node in the search tree. Zero for run-level events.
    phase
        Phase number (1–4). None for ``node_start`` events.
    score
        Performance score, populated for ``phase_complete`` with ``phase=2``.
    n_candidates
        Number of candidate prompts generated, populated for ``phase_complete``
        with ``phase=4``.
    error
        Error description, populated for ``phase_failed`` events.
    preset
        Preset name, populated for ``run_start`` events.
    dataset
        Dataset label, populated for ``run_start`` events.
    train_count
        Number of training records, populated for ``run_start`` events.
    test_count
        Number of test records, populated for ``run_start`` events.
    model
        Model name, populated for ``run_start`` events.
    budget
        Budget in USD, populated for ``run_start`` events.
    run_id
        Run identifier, populated for ``run_start`` events.
    message
        Human-readable message, populated for ``warning`` events.
    """

    event_type: EventType
    node_id: str = field(default="")
    depth: int = field(default=0)
    phase: int | None = field(default=None)
    score: float | None = field(default=None)
    n_candidates: int | None = field(default=None)
    error: str | None = field(default=None)
    preset: str | None = field(default=None)
    dataset: str | None = field(default=None)
    train_count: int | None = field(default=None)
    test_count: int | None = field(default=None)
    model: str | None = field(default=None)
    budget: float | None = field(default=None)
    run_id: str | None = field(default=None)
    message: str | None = field(default=None)


def make_progress_printer() -> Callable[[ProgressEvent], None]:
    """Return a progress callback that prints human-readable lines to stderr."""

    def on_progress(event: ProgressEvent) -> None:
        if event.event_type == "run_start":
            print(f"Starting optimization with {event.preset} preset", file=sys.stderr)
            print(f"Dataset: {event.dataset}", file=sys.stderr)
            print(
                f"Train records: {event.train_count}, Test records: {event.test_count}",
                file=sys.stderr,
            )
            print(f"Model: {event.model}", file=sys.stderr)
            print(f"Budget: ${event.budget}", file=sys.stderr)
            print(f"Starting DFS search (run_id: {event.run_id})...", file=sys.stderr)
        elif event.event_type == "warning":
            print(f"Warning: {event.message}", file=sys.stderr)
        elif event.event_type == "evaluating_test":
            print("Evaluating best prompt on test set...", file=sys.stderr)
        elif event.event_type == "node_start":
            prefix = f"[{event.node_id}]"
            print(f"{prefix} Starting...", file=sys.stderr)
        elif event.event_type == "phase_complete":
            prefix = f"[{event.node_id}]"
            name = _PHASE_NAMES.get(event.phase or 0, f"phase {event.phase}")
            if event.phase == 2 and event.score is not None:
                print(
                    f"{prefix} Phase {event.phase} ({name}): score={event.score:.3f}",
                    file=sys.stderr,
                )
            elif event.phase == 4 and event.n_candidates is not None:
                print(
                    f"{prefix} Phase {event.phase} ({name}): {event.n_candidates} candidate(s)",
                    file=sys.stderr,
                )
            else:
                print(f"{prefix} Phase {event.phase} ({name}): done", file=sys.stderr)
        elif event.event_type == "phase_failed":
            prefix = f"[{event.node_id}]"
            name = _PHASE_NAMES.get(event.phase or 0, f"phase {event.phase}")
            print(
                f"{prefix} Phase {event.phase} ({name}): FAILED — {event.error}",
                file=sys.stderr,
            )

    return on_progress
