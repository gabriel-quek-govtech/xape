"""Tests for the CLI argument parsing and dispatch."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from xape.cli import _handle_optimize, _parse_bool, main
from xape.phases.evaluator import TestEvaluationResult


class TestParseBool:
    @pytest.mark.parametrize("v", ["1", "true", "True", "TRUE", "yes", "Yes"])
    def test_truthy_values(self, v: str) -> None:
        assert _parse_bool(v) is True

    @pytest.mark.parametrize("v", ["0", "false", "False", "FALSE", "no", "No"])
    def test_falsy_values(self, v: str) -> None:
        assert _parse_bool(v) is False

    def test_invalid_raises_argument_type_error(self) -> None:
        with pytest.raises(argparse.ArgumentTypeError, match="expected true/false"):
            _parse_bool("maybe")


class TestHandleOptimize:
    """Tests for _handle_optimize: verifies kwargs are forwarded to optimize()."""

    def _make_args(self, **overrides: object) -> argparse.Namespace:
        defaults: dict[str, object] = dict(
            dataset="data.csv",
            train_dataset=None,
            test_dataset=None,
            test_ratio=0.2,
            prompt="You are helpful.",
            prompt_file=None,
            preset="standard",
            max_depth=None,
            max_nodes=None,
            budget=None,
            n_tolerance=None,
            max_branching_factor=None,
            case_level_analysis=None,
            model="gpt-4o-mini",
            api_key=None,
            base_url=None,
            max_errors_per_analysis=1000,
            batch_size=100,
            seed=None,
            runs_dir="runs",
            plugin_file=None,
            log_level="WARNING",
            output=None,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_forwards_all_kwargs_to_optimize(self) -> None:
        fake_result: dict[str, object] = {"best_prompt": "p"}
        with patch("xape.cli.optimize", return_value=fake_result) as mock_opt, \
             patch("xape.cli.render_results", return_value=""):
            _handle_optimize(self._make_args())
        mock_opt.assert_called_once()
        kwargs = mock_opt.call_args.kwargs
        assert kwargs["dataset"] == "data.csv"
        assert kwargs["prompt"] == "You are helpful."
        assert kwargs["preset"] == "standard"
        assert kwargs["model"] == "gpt-4o-mini"

    def test_value_error_exits_1(self) -> None:
        with patch("xape.cli.optimize", side_effect=ValueError("bad")), \
             pytest.raises(SystemExit) as exc_info:
            _handle_optimize(self._make_args())
        assert exc_info.value.code == 1

    def test_file_not_found_exits_1(self) -> None:
        with patch("xape.cli.optimize", side_effect=FileNotFoundError("missing")), \
             pytest.raises(SystemExit) as exc_info:
            _handle_optimize(self._make_args())
        assert exc_info.value.code == 1

    def test_unexpected_exception_exits_1(self) -> None:
        with patch("xape.cli.optimize", side_effect=RuntimeError("boom")), \
             pytest.raises(SystemExit) as exc_info:
            _handle_optimize(self._make_args())
        assert exc_info.value.code == 1

    def test_output_flag_writes_json(self, tmp_path: Path) -> None:
        out_file = tmp_path / "result.json"
        fake_result: dict[str, object] = {"best_prompt": "p", "score": 0.9}
        with patch("xape.cli.optimize", return_value=fake_result), \
             patch("xape.cli.render_results", return_value=""):
            _handle_optimize(self._make_args(output=str(out_file)))
        written = json.loads(out_file.read_text())
        assert written["best_prompt"] == "p"

    def test_preset_overrides_forwarded(self) -> None:
        fake_result: dict[str, object] = {}
        with patch("xape.cli.optimize", return_value=fake_result) as mock_opt, \
             patch("xape.cli.render_results", return_value=""):
            _handle_optimize(self._make_args(
                preset="basic",
                max_depth=2,
                budget=1.0,
            ))
        kwargs = mock_opt.call_args.kwargs
        assert kwargs["preset"] == "basic"
        assert kwargs["max_depth"] == 2
        assert kwargs["budget"] == 1.0


class TestMain:
    """Tests for main(): argument parsing via sys.argv."""

    def test_no_command_exits_1(self) -> None:
        with patch.object(sys, "argv", ["xape"]), \
             pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    def test_optimize_dispatches_to_handle_optimize(self) -> None:
        argv = ["xape", "optimize", "--dataset", "d.csv", "--prompt", "p"]
        fake_result: dict[str, object] = {}
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.optimize", return_value=fake_result), \
             patch("xape.cli.render_results", return_value=""):
            main()  # should not raise

    def test_case_level_analysis_true(self) -> None:
        argv = [
            "xape", "optimize",
            "--dataset", "d.csv", "--prompt", "p",
            "--case-level-analysis", "true",
        ]
        fake_result: dict[str, object] = {}
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.optimize", return_value=fake_result) as mock_opt, \
             patch("xape.cli.render_results", return_value=""):
            main()
        assert mock_opt.call_args.kwargs["case_level_analysis"] is True

    def test_case_level_analysis_false(self) -> None:
        argv = [
            "xape", "optimize",
            "--dataset", "d.csv", "--prompt", "p",
            "--case-level-analysis", "false",
        ]
        fake_result: dict[str, object] = {}
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.optimize", return_value=fake_result) as mock_opt, \
             patch("xape.cli.render_results", return_value=""):
            main()
        assert mock_opt.call_args.kwargs["case_level_analysis"] is False

    def test_dataset_and_train_dataset_mutually_exclusive(self) -> None:
        argv = [
            "xape", "optimize",
            "--dataset", "d.csv", "--train-dataset", "t.csv",
            "--prompt", "p",
        ]
        with patch.object(sys, "argv", argv), \
             pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2  # argparse error

    def test_plugin_file_loads_metric(self, tmp_path: Path) -> None:
        plugin = tmp_path / "plugin.py"
        plugin.write_text("def metric(gt, preds): return 1.0\n")
        argv = [
            "xape", "optimize",
            "--dataset", "d.csv", "--prompt", "p",
            "--plugin-file", str(plugin),
        ]
        fake_result: dict[str, object] = {}
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.optimize", return_value=fake_result) as mock_opt, \
             patch("xape.cli.render_results", return_value=""):
            main()
        assert "metric" in mock_opt.call_args.kwargs

    def test_plugin_file_not_found_exits_1(self) -> None:
        argv = [
            "xape", "optimize",
            "--dataset", "d.csv", "--prompt", "p",
            "--plugin-file", "/nonexistent/plugin.py",
        ]
        with patch.object(sys, "argv", argv), \
             pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# TestHandleEvaluate
# ---------------------------------------------------------------------------


def _make_fake_eval_result(score: float = 0.75, n: int = 2) -> TestEvaluationResult:
    return TestEvaluationResult(
        system_prompt="Best prompt",
        test_metric_score=score,
        num_test_records=n,
        test_outputs=["out"] * n,
    )


class TestHandleEvaluate:
    """Tests for _handle_evaluate: loads results.json and evaluates."""

    def _make_args(self, runs_dir: str = "runs", **overrides: object) -> argparse.Namespace:
        defaults: dict[str, object] = dict(
            run_id="abc123",
            runs_dir=runs_dir,
            model="gpt-4o-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            plugin_file=None,
            log_level="WARNING",
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _write_results(
        self,
        runs_dir: Path,
        run_id: str,
        data_file: str,
        indices: list[int],
        best_prompt: str = "Best prompt",
    ) -> None:
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        results = {
            "run_id": run_id,
            "best_prompt": best_prompt,
            "test": {
                "filename": data_file,
                "indices": indices,
                "records_count": len(indices) or 3,
                "initial_metric_score": 0.5,
                "metric_score": 0.8,
            },
        }
        (run_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")

    def _fake_records(self) -> list[dict[str, str]]:
        return [
            {"input": "q1", "label": "a"},
            {"input": "q2", "label": "b"},
            {"input": "q3", "label": "c"},
        ]

    def test_calls_evaluate_on_test_set_and_prints_score(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from xape.cli import _handle_evaluate

        self._write_results(tmp_path, "abc123", "data.csv", [0, 1])
        fake_result = _make_fake_eval_result(score=0.75, n=2)

        with patch("xape.cli.load", return_value=self._fake_records()), \
             patch("xape.cli.evaluate_on_test_set", return_value=fake_result), \
             patch("xape.cli.DefaultAdapter"):
            _handle_evaluate(self._make_args(runs_dir=str(tmp_path)))

        captured = capsys.readouterr()
        assert "0.7500" in captured.out
        assert "2" in captured.out  # num_test_records

    def test_reconstruct_test_set_with_indices(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        self._write_results(tmp_path, "abc123", "data.csv", [0, 2])
        records = self._fake_records()

        with patch("xape.cli.load", return_value=records), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result()) as mock_eval, \
             patch("xape.cli.DefaultAdapter"):
            _handle_evaluate(self._make_args(runs_dir=str(tmp_path)))

        call_kwargs = mock_eval.call_args.kwargs
        assert call_kwargs["test_records"] == [records[0], records[2]]
        assert call_kwargs["test_ground_truth"] == ["a", "c"]

    def test_reconstruct_test_set_without_indices_uses_full_file(
        self, tmp_path: Path
    ) -> None:
        from xape.cli import _handle_evaluate

        self._write_results(tmp_path, "abc123", "data.csv", [])
        records = self._fake_records()

        with patch("xape.cli.load", return_value=records), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result()) as mock_eval, \
             patch("xape.cli.DefaultAdapter"):
            _handle_evaluate(self._make_args(runs_dir=str(tmp_path)))

        call_kwargs = mock_eval.call_args.kwargs
        assert call_kwargs["test_records"] == records
        assert call_kwargs["test_ground_truth"] == ["a", "b", "c"]

    def test_best_prompt_forwarded_to_evaluate(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        self._write_results(
            tmp_path, "abc123", "data.csv", [], best_prompt="Custom prompt"
        )

        with patch("xape.cli.load", return_value=self._fake_records()), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result()) as mock_eval, \
             patch("xape.cli.DefaultAdapter"):
            _handle_evaluate(self._make_args(runs_dir=str(tmp_path)))

        assert mock_eval.call_args.kwargs["best_system_prompt"] == "Custom prompt"

    def test_missing_run_exits_1(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        with pytest.raises(SystemExit) as exc_info:
            _handle_evaluate(self._make_args(runs_dir=str(tmp_path), run_id="nonexistent"))
        assert exc_info.value.code == 1

    def test_missing_api_key_exits_1(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        self._write_results(tmp_path, "abc123", "data.csv", [])

        with patch("xape.cli.load", return_value=self._fake_records()), \
             patch.dict("os.environ", {}, clear=True), \
             pytest.raises(SystemExit) as exc_info:
            _handle_evaluate(
                self._make_args(runs_dir=str(tmp_path), api_key=None, base_url="https://x")
            )
        assert exc_info.value.code == 1

    def test_plugin_metric_used(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        plugin = tmp_path / "plugin.py"
        plugin.write_text("def metric(gt, preds): return 0.99\n")
        self._write_results(tmp_path, "abc123", "data.csv", [])

        with patch("xape.cli.load", return_value=self._fake_records()), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result()) as mock_eval, \
             patch("xape.cli.DefaultAdapter"):
            _handle_evaluate(
                self._make_args(runs_dir=str(tmp_path), plugin_file=str(plugin))
            )

        call_kwargs = mock_eval.call_args.kwargs
        # The metric callable should be the one from the plugin (returns 0.99)
        assert call_kwargs["metric"]([], []) == pytest.approx(0.99)

    def test_plugin_adapter_used_skips_default_adapter(self, tmp_path: Path) -> None:
        from xape.cli import _handle_evaluate

        plugin = tmp_path / "plugin.py"
        plugin.write_text(
            "class adapter:\n"
            "    def __call__(self, prompt, records): return [], None\n"
            "adapter = adapter()\n"
        )
        self._write_results(tmp_path, "abc123", "data.csv", [])

        with patch("xape.cli.load", return_value=self._fake_records()), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result()), \
             patch("xape.cli.DefaultAdapter") as mock_default_adapter:
            _handle_evaluate(
                self._make_args(runs_dir=str(tmp_path), plugin_file=str(plugin))
            )

        # DefaultAdapter should NOT be constructed when plugin provides adapter
        mock_default_adapter.assert_not_called()


class TestMainEvaluate:
    """Tests for main(): evaluate subcommand dispatching."""

    def test_evaluate_dispatches_to_handle_evaluate(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "abc123"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps({
                "best_prompt": "p",
                "test": {"filename": "d.csv", "indices": [], "records_count": 1,
                         "initial_metric_score": 0.5, "metric_score": 0.8},
            }),
            encoding="utf-8",
        )
        argv = [
            "xape", "evaluate",
            "--run-id", "abc123",
            "--runs-dir", str(tmp_path),
            "--api-key", "sk-test",
            "--base-url", "https://api.openai.com/v1",
        ]
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.load", return_value=[{"input": "x", "label": "1"}]), \
             patch("xape.cli.evaluate_on_test_set", return_value=_make_fake_eval_result(n=1)), \
             patch("xape.cli.DefaultAdapter"):
            main()  # should not raise

    def test_evaluate_run_id_required(self) -> None:
        argv = ["xape", "evaluate"]
        with patch.object(sys, "argv", argv), \
             pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2  # argparse error


# ---------------------------------------------------------------------------
# TestHandleDisplay / TestMainDisplay
# ---------------------------------------------------------------------------


class TestHandleDisplay:
    """Tests for _handle_display: loads results.json and prints render output."""

    def _write_results(self, runs_dir: Path, run_id: str) -> None:
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text(
            json.dumps({"run_id": run_id, "initial_prompt": "p", "best_prompt": "p"}),
            encoding="utf-8",
        )

    def test_prints_render_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from xape.cli import _handle_display

        self._write_results(tmp_path, "abc123")
        with patch("xape.cli.render_results", return_value="RENDER_OUTPUT"):
            _handle_display(argparse.Namespace(run_id="abc123", runs_dir=str(tmp_path)))
        assert "RENDER_OUTPUT" in capsys.readouterr().out

    def test_render_results_called_with_result_and_runs_dir(
        self, tmp_path: Path
    ) -> None:
        from xape.cli import _handle_display

        self._write_results(tmp_path, "abc123")
        with patch("xape.cli.render_results", return_value="") as mock_render:
            _handle_display(argparse.Namespace(run_id="abc123", runs_dir=str(tmp_path)))
        mock_render.assert_called_once()
        call_args = mock_render.call_args
        assert call_args.args[0]["run_id"] == "abc123"
        assert call_args.args[1] == str(tmp_path)

    def test_missing_run_exits_1(self, tmp_path: Path) -> None:
        from xape.cli import _handle_display

        with pytest.raises(SystemExit) as exc_info:
            _handle_display(
                argparse.Namespace(run_id="nonexistent", runs_dir=str(tmp_path))
            )
        assert exc_info.value.code == 1


class TestMainDisplay:
    """Tests for main(): display subcommand dispatching."""

    def test_display_dispatches(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "abc123"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps({"run_id": "abc123", "initial_prompt": "p", "best_prompt": "p"}),
            encoding="utf-8",
        )
        argv = ["xape", "display", "--run-id", "abc123", "--runs-dir", str(tmp_path)]
        with patch.object(sys, "argv", argv), \
             patch("xape.cli.render_results", return_value=""):
            main()  # should not raise

    def test_run_id_required_exits_2(self) -> None:
        argv = ["xape", "display"]
        with patch.object(sys, "argv", argv), \
             pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2  # argparse error
