"""Tests for xape.storage — NodeResult schema and JSON persistence.

US-015 acceptance criteria:
  - One JSON file written per node at runs/<run_id>/node_<id>.json on completion
  - File contains all NodeResult fields
  - File is human-readable (pretty-printed JSON)

US-026 acceptance criteria:
  - Each node_*.json includes phase_details with per-phase duration and cost
  - Each phase entry contains duration_seconds: float and cost_usd: float
  - Nodes that failed mid-way include only completed phases
  - storage/reader.py deserialises phase_details back to typed PhaseDetail objects
  - Existing node files without phase_details are read back without error
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xape.storage.reader import load_nodes
from xape.storage.schema import NodeResult, PhaseDetail
from xape.storage.writer import write

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_node_result(**overrides: Any) -> NodeResult:
    defaults = dict(
        node_id="node_001",
        parent_id=None,
        depth=0,
        system_prompt="You are a helpful assistant.",
        performance=0.85,
        systemic_issues="Model tends to be verbose.",
        case_level_error_analysis=None,
        explanations="Be more concise.",
        updated_system_prompts=["Be concise. You are a helpful assistant."],
        cost_usd=0.02,
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
    )
    return NodeResult(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# NodeResult schema
# ---------------------------------------------------------------------------

class TestNodeResultSchema:
    def test_instantiates_with_all_fields(self) -> None:
        result = make_node_result()
        assert result.node_id == "node_001"
        assert result.parent_id is None
        assert result.depth == 0
        assert result.system_prompt == "You are a helpful assistant."
        assert result.performance == 0.85
        assert result.systemic_issues == "Model tends to be verbose."
        assert result.case_level_error_analysis is None
        assert result.explanations == "Be more concise."
        assert result.updated_system_prompts == ["Be concise. You are a helpful assistant."]
        assert result.cost_usd == 0.02
        assert isinstance(result.timestamp, datetime)

    def test_parent_id_can_be_non_none(self) -> None:
        result = make_node_result(parent_id="node_000")
        assert result.parent_id == "node_000"

    def test_case_level_error_analysis_can_be_non_none(self) -> None:
        result = make_node_result(case_level_error_analysis="Case 1: wrong output.")
        assert result.case_level_error_analysis == "Case 1: wrong output."

    def test_updated_system_prompts_can_be_empty(self) -> None:
        result = make_node_result(updated_system_prompts=[])
        assert result.updated_system_prompts == []


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class TestWriter:
    def test_write_creates_file_at_correct_path(self, tmp_path: Path) -> None:
        result = make_node_result(node_id="abc123")
        path = write(result, run_id="run_001", runs_dir=tmp_path)
        assert path == tmp_path / "run_001" / "abc123.json"
        assert path.exists()

    def test_write_creates_run_directory_if_missing(self, tmp_path: Path) -> None:
        result = make_node_result(node_id="abc123")
        write(result, run_id="new_run", runs_dir=tmp_path)
        assert (tmp_path / "new_run").is_dir()

    def test_write_file_contains_all_node_result_fields(self, tmp_path: Path) -> None:
        result = make_node_result(
            node_id="x1",
            parent_id="x0",
            case_level_error_analysis="Some analysis.",
        )
        path = write(result, run_id="r1", runs_dir=tmp_path)
        data = json.loads(path.read_text())
        assert data["node_id"] == "x1"
        assert data["parent_id"] == "x0"
        assert data["depth"] == 0
        assert data["system_prompt"] == "You are a helpful assistant."
        assert data["performance"] == 0.85
        assert data["systemic_issues"] == "Model tends to be verbose."
        assert data["case_level_error_analysis"] == "Some analysis."
        assert data["explanations"] == "Be more concise."
        assert data["updated_system_prompts"] == ["Be concise. You are a helpful assistant."]
        assert data["cost_usd"] == 0.02
        assert "timestamp" in data

    def test_write_null_fields_serialised_as_null(self, tmp_path: Path) -> None:
        result = make_node_result(parent_id=None, case_level_error_analysis=None)
        path = write(result, run_id="r2", runs_dir=tmp_path)
        data = json.loads(path.read_text())
        assert data["parent_id"] is None
        assert data["case_level_error_analysis"] is None

    def test_write_produces_pretty_printed_json(self, tmp_path: Path) -> None:
        result = make_node_result()
        path = write(result, run_id="r3", runs_dir=tmp_path)
        raw = path.read_text()
        assert "\n" in raw
        assert "  " in raw  # at least 2-space indent present

    def test_write_returns_path_to_written_file(self, tmp_path: Path) -> None:
        result = make_node_result(node_id="ret_test")
        path = write(result, run_id="r4", runs_dir=tmp_path)
        assert isinstance(path, Path)
        assert path.name == "ret_test.json"


# ---------------------------------------------------------------------------
# PhaseDetail schema
# ---------------------------------------------------------------------------

class TestPhaseDetailSchema:
    def test_instantiates_with_duration_and_cost(self) -> None:
        detail = PhaseDetail(duration_seconds=1.23, cost_usd=0.005)
        assert detail.duration_seconds == 1.23
        assert detail.cost_usd == 0.005

    def test_is_frozen(self) -> None:
        import dataclasses

        import pytest
        detail = PhaseDetail(duration_seconds=0.5, cost_usd=0.001)
        assert dataclasses.fields(detail)
        with pytest.raises(Exception):
            setattr(detail, "duration_seconds", 99.0)


# ---------------------------------------------------------------------------
# NodeResult with phase_details
# ---------------------------------------------------------------------------

class TestNodeResultPhaseDetails:
    def test_phase_details_defaults_to_empty_dict(self) -> None:
        result = make_node_result()
        assert result.phase_details == {}

    def test_phase_details_can_be_populated(self) -> None:
        details = {
            "run": PhaseDetail(duration_seconds=0.5, cost_usd=0.01),
            "evaluate": PhaseDetail(duration_seconds=0.01, cost_usd=0.0),
        }
        result = make_node_result(phase_details=details)
        assert result.phase_details["run"].duration_seconds == 0.5
        assert result.phase_details["evaluate"].cost_usd == 0.0


# ---------------------------------------------------------------------------
# Writer — phase_details serialization
# ---------------------------------------------------------------------------

class TestWriterPhaseDetails:
    def test_write_serialises_phase_details(self, tmp_path: Path) -> None:
        details = {
            "run": PhaseDetail(duration_seconds=1.5, cost_usd=0.02),
            "evaluate": PhaseDetail(duration_seconds=0.1, cost_usd=0.0),
        }
        result = make_node_result(phase_details=details)
        path = write(result, run_id="r_pd", runs_dir=tmp_path)
        data = json.loads(path.read_text())
        assert "phase_details" in data
        assert data["phase_details"]["run"]["duration_seconds"] == 1.5
        assert data["phase_details"]["run"]["cost_usd"] == 0.02
        assert data["phase_details"]["evaluate"]["cost_usd"] == 0.0

    def test_write_serialises_empty_phase_details(self, tmp_path: Path) -> None:
        result = make_node_result()
        path = write(result, run_id="r_empty_pd", runs_dir=tmp_path)
        data = json.loads(path.read_text())
        assert "phase_details" in data
        assert data["phase_details"] == {}


# ---------------------------------------------------------------------------
# Reader — phase_details deserialization
# ---------------------------------------------------------------------------

class TestReaderPhaseDetails:
    def _write_raw_node(
        self, run_dir: Path, node_id: str, extra: dict[str, Any] | None = None
    ) -> None:
        """Write a minimal raw JSON node file directly to disk."""
        run_dir.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {
            "node_id": node_id,
            "parent_id": None,
            "depth": 0,
            "system_prompt": "Test prompt",
            "performance": 0.8,
            "cost_usd": 0.01,
            "timestamp": "2026-01-01T12:00:00",
            "systemic_issues": None,
            "case_level_error_analysis": None,
            "explanations": None,
            "updated_system_prompts": [],
            "failed_phase": None,
            "failure_reason": None,
        }
        if extra:
            data.update(extra)
        (run_dir / f"{node_id}.json").write_text(json.dumps(data))

    def test_reader_reconstructs_phase_details_as_typed_objects(
        self, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "run1"
        self._write_raw_node(
            run_dir,
            "node_0",
            extra={
                "phase_details": {
                    "run": {"duration_seconds": 2.0, "cost_usd": 0.03},
                    "evaluate": {"duration_seconds": 0.05, "cost_usd": 0.0},
                }
            },
        )
        nodes = load_nodes("run1", tmp_path)
        assert len(nodes) == 1
        assert isinstance(nodes[0].phase_details["run"], PhaseDetail)
        assert nodes[0].phase_details["run"].duration_seconds == 2.0
        assert nodes[0].phase_details["run"].cost_usd == 0.03
        assert nodes[0].phase_details["evaluate"].cost_usd == 0.0

    def test_reader_handles_missing_phase_details_key(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run2"
        self._write_raw_node(run_dir, "node_0")
        nodes = load_nodes("run2", tmp_path)
        assert len(nodes) == 1
        assert nodes[0].phase_details == {}

    def test_reader_handles_empty_phase_details_dict(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run3"
        self._write_raw_node(run_dir, "node_0", extra={"phase_details": {}})
        nodes = load_nodes("run3", tmp_path)
        assert nodes[0].phase_details == {}
