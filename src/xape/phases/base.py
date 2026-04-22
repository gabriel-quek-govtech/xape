"""Callable protocols for the analysis phase."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ErrorDetector(Protocol):
    """Callable protocol for detecting errors in system outputs.

    An error detector is called during Phase 3 (error analysis) to determine
    which records constitute errors. The default behavior is to compare
    output != label, but this protocol allows customization for complex types.

    Signature::

        error_detector(output, label) -> bool

    Parameters
    ----------
    output:
        The system output for a single record. May be a string, Pydantic
        model instance, dict, or any other type.
    label:
        The ground truth label for that record. May be an int, str, list,
        or any other type compatible with the dataset.

    Returns
    -------
    bool
        True if the output is an error (i.e., incorrect), False if correct.

    Implementing a custom error detector
    ------------------------------------
    Any callable that accepts two positional arguments and returns a bool
    satisfies this protocol — no subclassing required::

        from pydantic import BaseModel

        class MultiLabelOutput(BaseModel):
            labels: list[int]

        def multi_label_error_detector(
            output: MultiLabelOutput,
            label: list[int],
        ) -> bool:
            return set(output.labels) != set(label)

    """

    def __call__(self, output: Any, label: Any) -> bool: ...
