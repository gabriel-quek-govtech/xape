"""Tests for ProgressEvent and make_progress_printer() — run-level events."""

import pytest

from xape.tree.progress import ProgressEvent, make_progress_printer


class TestProgressEventRunLevelFields:
    def test_run_start_event_carries_summary_fields(self) -> None:
        e = ProgressEvent(
            event_type="run_start",
            preset="standard",
            dataset="data.csv",
            train_count=8,
            test_count=2,
            model="gpt-4o-mini",
            budget=20.0,
            run_id="abc12345",
        )
        assert e.event_type == "run_start"
        assert e.preset == "standard"
        assert e.dataset == "data.csv"
        assert e.train_count == 8
        assert e.test_count == 2
        assert e.model == "gpt-4o-mini"
        assert e.budget == 20.0
        assert e.run_id == "abc12345"

    def test_warning_event_carries_message(self) -> None:
        e = ProgressEvent(event_type="warning", message="Branch node_0: timed out")
        assert e.event_type == "warning"
        assert e.message == "Branch node_0: timed out"

    def test_evaluating_test_event_requires_no_extra_fields(self) -> None:
        e = ProgressEvent(event_type="evaluating_test")
        assert e.event_type == "evaluating_test"

    def test_run_level_events_default_node_id_and_depth(self) -> None:
        e = ProgressEvent(event_type="run_start")
        assert e.node_id == ""
        assert e.depth == 0


class TestMakeProgressPrinterRunLevelEvents:
    def test_run_start_prints_preset(self, capsys: pytest.CaptureFixture[str]) -> None:
        printer = make_progress_printer()
        printer(
            ProgressEvent(
                event_type="run_start",
                preset="basic",
                dataset="d.csv",
                train_count=10,
                test_count=3,
                model="gpt-4o",
                budget=5.0,
                run_id="aabbccdd",
            )
        )
        err = capsys.readouterr().err
        assert "basic" in err

    def test_run_start_prints_dataset(self, capsys: pytest.CaptureFixture[str]) -> None:
        printer = make_progress_printer()
        printer(
            ProgressEvent(
                event_type="run_start",
                preset="standard",
                dataset="mydata.csv",
                train_count=8,
                test_count=2,
                model="gpt-4o-mini",
                budget=20.0,
                run_id="11223344",
            )
        )
        err = capsys.readouterr().err
        assert "mydata.csv" in err

    def test_run_start_prints_train_and_test_counts(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        printer = make_progress_printer()
        printer(
            ProgressEvent(
                event_type="run_start",
                preset="standard",
                dataset="d.csv",
                train_count=80,
                test_count=20,
                model="gpt-4o-mini",
                budget=20.0,
                run_id="aabbccdd",
            )
        )
        err = capsys.readouterr().err
        assert "80" in err
        assert "20" in err

    def test_run_start_prints_model_and_budget(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        printer = make_progress_printer()
        printer(
            ProgressEvent(
                event_type="run_start",
                preset="complete",
                dataset="d.csv",
                train_count=8,
                test_count=2,
                model="gpt-4o",
                budget=100.0,
                run_id="aabbccdd",
            )
        )
        err = capsys.readouterr().err
        assert "gpt-4o" in err
        assert "100" in err

    def test_run_start_prints_run_id(self, capsys: pytest.CaptureFixture[str]) -> None:
        printer = make_progress_printer()
        printer(
            ProgressEvent(
                event_type="run_start",
                preset="standard",
                dataset="d.csv",
                train_count=8,
                test_count=2,
                model="gpt-4o-mini",
                budget=20.0,
                run_id="deadbeef",
            )
        )
        err = capsys.readouterr().err
        assert "deadbeef" in err

    def test_warning_prints_message(self, capsys: pytest.CaptureFixture[str]) -> None:
        printer = make_progress_printer()
        printer(ProgressEvent(event_type="warning", message="Branch node_99: exploded"))
        err = capsys.readouterr().err
        assert "node_99" in err

    def test_evaluating_test_prints_to_stderr(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        printer = make_progress_printer()
        printer(ProgressEvent(event_type="evaluating_test"))
        out, err = capsys.readouterr()
        assert "test" in err.lower()
        assert out == ""
