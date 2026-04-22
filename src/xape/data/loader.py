"""Data loader for xape.

Standard internal format
------------------------
``load()`` returns ``list[dict[str, Any]]``.  Each dict represents one record
and has two required keys:

    "input"   — the task input, passed to the LLM adapter
    "label"   — the ground truth label, used for evaluation

See ``SPECIFICATIONS.md`` § *Data Management* for the full contract and error
behavior table.

Supported formats
-----------------
CSV   Must have ``input`` and ``label`` as column headers (first row).
JSON  Must be a JSON array of objects; each object must have ``input`` and
      ``label`` keys.
"""

import csv
import json
from pathlib import Path
from typing import Any

_SUPPORTED = {".csv", ".json"}


def load(path: str | Path) -> list[dict[str, Any]]:
    """Load a dataset from *path* and return a list of records.

    Parameters
    ----------
    path:
        Path to a ``.csv`` or ``.json`` file.

    Returns
    -------
    list[dict[str, Any]]
        One dict per record with keys ``"input"`` and ``"label"``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the file extension is unsupported, the content is malformed,
        required columns/fields are missing, or the dataset is empty.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in _SUPPORTED:
        raise ValueError(
            f"Unsupported file format '{suffix}': expected one of {sorted(_SUPPORTED)}"
        )

    if suffix == ".csv":
        return _load_csv(path)
    return _load_json(path)


def _load_csv(path: Path) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "input" not in fieldnames:
            raise ValueError(f"missing required column 'input' in '{path}'")
        if "label" not in fieldnames:
            raise ValueError(f"missing required column 'label' in '{path}'")
        # DictReader already returns OrderedDict-like objects; convert directly to list.
        # Avoid creating intermediate list then iterating again by converting in one pass.
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError(f"Dataset is empty: '{path}' contains no records")

    return rows


def _load_json(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed JSON in '{path}': {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(
            f"expected a list of objects in '{path}', got {type(data).__name__}"
        )

    if not data:
        raise ValueError(f"Dataset is empty: '{path}' contains no records")

    # Single-pass validation and conversion: validate each item and build result simultaneously.
    result: list[dict[str, Any]] = []
    for i, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(
                f"expected a list of objects in '{path}', "
                f"got list of {type(record).__name__}"
            )
        if "input" not in record:
            raise ValueError(
                f"missing required field 'input' in record {i} of '{path}'"
            )
        if "label" not in record:
            raise ValueError(
                f"missing required field 'label' in record {i} of '{path}'"
            )
        result.append(dict(record))

    return result
