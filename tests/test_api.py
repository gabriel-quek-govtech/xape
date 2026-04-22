"""Tests for xape.api.optimize() — TASK-043 / US-021."""

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import xape
from xape.api import optimize

# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

_TRAIN = [{"input": f"q{i}", "label": f"a{i}"} for i in range(8)]
_TEST = [{"input": f"tq{i}", "label": f"ta{i}"} for i in range(2)]
_ALL = _TRAIN + _TEST


def _node(performance: float = 0.9) -> MagicMock:
    n = MagicMock()
    n.performance = performance
    return n


def _test_result(num_records: int = 2, score: float = 0.8) -> MagicMock:
    r = MagicMock()
    r.num_test_records = num_records
    r.test_metric_score = score
    return r


# ---------------------------------------------------------------------------
# Fixture: patch all I/O so no network or disk access occurs
# ---------------------------------------------------------------------------


def _root_node(performance: float = 0.5) -> MagicMock:
    n = MagicMock()
    n.node_id = "node_0"
    n.performance = performance
    return n


@pytest.fixture()
def mocks(monkeypatch: pytest.MonkeyPatch) -> Generator[dict[str, Any], None, None]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    with (
        patch("xape.api.load", return_value=_ALL) as mock_load,
        patch("xape.api.split", return_value=(_TRAIN, _TEST)) as mock_split,
        patch("xape.api.validate_runs_dir"),
        patch(
            "xape.api.search", return_value=("Improved prompt", _node(), 0.05, [], False)
        ) as mock_search,
        patch(
            "xape.api.evaluate_on_test_set", return_value=_test_result()
        ) as mock_eval,
        patch(
            "xape.api.load_nodes", return_value=[_root_node()]
        ) as mock_load_nodes,
        patch("xape.api.OptimizerLLM"),
        patch("xape.api.DefaultAdapter"),
    ):
        yield {
            "load": mock_load,
            "split": mock_split,
            "search": mock_search,
            "eval": mock_eval,
            "load_nodes": mock_load_nodes,
        }


# ---------------------------------------------------------------------------
# Smoke test: re-export from xape package
# ---------------------------------------------------------------------------


def test_optimize_importable_from_xape_package() -> None:
    assert xape.optimize is optimize


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


class TestArgumentValidation:
    def test_dataset_and_train_dataset_mutually_exclusive(
        self, mocks: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            optimize(
                dataset="data.csv",
                train_dataset="train.csv",
                prompt="p",
            )

    def test_neither_dataset_nor_train_raises(self, mocks: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            optimize(prompt="p")

    def test_train_dataset_without_test_dataset_raises(
        self, mocks: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="test_dataset"):
            optimize(train_dataset="train.csv", prompt="p")

    def test_prompt_and_prompt_file_mutually_exclusive(
        self, mocks: dict[str, Any], tmp_path: Any
    ) -> None:
        pf = tmp_path / "p.txt"
        pf.write_text("hello")
        with pytest.raises(ValueError, match="mutually exclusive"):
            optimize(dataset="data.csv", prompt="p", prompt_file=str(pf))

    def test_neither_prompt_nor_prompt_file_raises(
        self, mocks: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError):
            optimize(dataset="data.csv")

    def test_unknown_preset_raises(self, mocks: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="Unknown preset"):
            optimize(dataset="data.csv", prompt="p", preset="turbo")

    def test_missing_api_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        with (
            patch("xape.api.load", return_value=_ALL),
            patch("xape.api.split", return_value=(_TRAIN, _TEST)),
            patch("xape.api.validate_runs_dir"),
            patch("xape.api.OptimizerLLM"),
            patch("xape.api.DefaultAdapter"),
        ):
            with pytest.raises(ValueError, match="API key"):
                optimize(dataset="data.csv", prompt="p")

    def test_missing_base_url_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with (
            patch("xape.api.load", return_value=_ALL),
            patch("xape.api.split", return_value=(_TRAIN, _TEST)),
            patch("xape.api.validate_runs_dir"),
            patch("xape.api.OptimizerLLM"),
            patch("xape.api.DefaultAdapter"),
        ):
            with pytest.raises(ValueError, match="base URL"):
                optimize(dataset="data.csv", prompt="p")


# ---------------------------------------------------------------------------
# Dataset routing
# ---------------------------------------------------------------------------


class TestDatasetRouting:
    def test_single_dataset_calls_load_and_split(
        self, mocks: dict[str, Any]
    ) -> None:
        optimize(dataset="data.csv", prompt="p")

        mocks["load"].assert_called_once_with("data.csv")
        mocks["split"].assert_called_once()

    def test_pre_split_calls_load_twice_no_split(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["load"].side_effect = [_TRAIN, _TEST]
        optimize(
            train_dataset="train.csv",
            test_dataset="test.csv",
            prompt="p",
        )

        assert mocks["load"].call_count == 2
        mocks["split"].assert_not_called()

    def test_dataset_label_reflects_path(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="my_data.csv", prompt="p")
        assert "my_data.csv" in result["dataset"]

    def test_pre_split_dataset_label_contains_both_paths(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["load"].side_effect = [_TRAIN, _TEST]
        result = optimize(
            train_dataset="train.csv",
            test_dataset="test.csv",
            prompt="p",
        )
        assert "train.csv" in result["dataset"]
        assert "test.csv" in result["dataset"]


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------


class TestPromptLoading:
    def test_prompt_string_passed_to_search(self, mocks: dict[str, Any]) -> None:
        optimize(dataset="data.csv", prompt="my system prompt")

        _, kwargs = mocks["search"].call_args
        assert kwargs["initial_system_prompt"] == "my system prompt"

    def test_prompt_file_content_passed_to_search(
        self, mocks: dict[str, Any], tmp_path: Any
    ) -> None:
        pf = tmp_path / "prompt.txt"
        pf.write_text("  file prompt  \n")
        optimize(dataset="data.csv", prompt_file=str(pf))

        _, kwargs = mocks["search"].call_args
        assert kwargs["initial_system_prompt"] == "file prompt"


# ---------------------------------------------------------------------------
# Config building
# ---------------------------------------------------------------------------


class TestConfigBuilding:
    def test_preset_defaults_used_when_no_overrides(
        self, mocks: dict[str, Any]
    ) -> None:
        from xape.config import presets

        optimize(dataset="data.csv", prompt="p", preset="basic")
        _, kwargs = mocks["search"].call_args
        cfg = kwargs["config"]
        assert cfg.max_depth == presets.basic.max_depth
        assert cfg.budget == presets.basic.budget

    @pytest.mark.parametrize(
        "override,field",
        [
            ({"max_depth": 99}, "max_depth"),
            ({"max_nodes": 7}, "max_nodes"),
            ({"budget": 3.14}, "budget"),
            ({"n_tolerance": 5}, "n_tolerance"),
            ({"max_branching_factor": 9}, "max_branching_factor"),
        ],
    )
    def test_per_field_override_takes_precedence(
        self, mocks: dict[str, Any], override: dict[str, Any], field: str
    ) -> None:
        optimize(dataset="data.csv", prompt="p", **override)
        _, kwargs = mocks["search"].call_args
        assert getattr(kwargs["config"], field) == override[field]


# ---------------------------------------------------------------------------
# Return shape
# ---------------------------------------------------------------------------


class TestReturnShape:
    def test_result_has_expected_top_level_keys(
        self, mocks: dict[str, Any]
    ) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        for key in (
            "run_id",
            "dataset",
            "initial_prompt",
            "best_prompt",
            "preset",
            "config",
            "train",
            "test",
        ):
            assert key in result

    def test_best_prompt_matches_search_output(self, mocks: dict[str, Any]) -> None:
        mocks["search"].return_value = ("Best ever", _node(), 0.01, [], False)
        result = optimize(dataset="data.csv", prompt="p")
        assert result["best_prompt"] == "Best ever"

    def test_initial_prompt_preserved(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="original")
        assert result["initial_prompt"] == "original"

    def test_train_block_shape(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert "records_count" in result["train"]
        assert "initial_metric_score" in result["train"]
        assert "best_metric_score" in result["train"]
        assert "total_cost_usd" in result["train"]

    def test_test_block_shape(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert "filename" in result["test"]
        assert "indices" in result["test"]
        assert "records_count" in result["test"]
        assert "initial_metric_score" in result["test"]
        assert "metric_score" in result["test"]

    def test_test_filename_single_dataset(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert result["test"]["filename"] == "data.csv"

    def test_test_indices_single_dataset(self, mocks: dict[str, Any]) -> None:
        # _ALL = _TRAIN + _TEST; split mock returns (_TRAIN, _TEST)
        # _TEST records are at positions 8 and 9 in _ALL
        result = optimize(dataset="data.csv", prompt="p")
        assert result["test"]["indices"] == [8, 9]

    def test_test_filename_pre_split(self, mocks: dict[str, Any]) -> None:
        mocks["load"].side_effect = [_TRAIN, _TEST]
        result = optimize(train_dataset="train.csv", test_dataset="test.csv", prompt="p")
        assert result["test"]["filename"] == "test.csv"

    def test_test_indices_empty_for_pre_split(self, mocks: dict[str, Any]) -> None:
        mocks["load"].side_effect = [_TRAIN, _TEST]
        result = optimize(train_dataset="train.csv", test_dataset="test.csv", prompt="p")
        assert result["test"]["indices"] == []

    def test_train_initial_score_from_root_node(self, mocks: dict[str, Any]) -> None:
        mocks["load_nodes"].return_value = [_root_node(performance=0.42)]
        result = optimize(dataset="data.csv", prompt="p")
        assert result["train"]["initial_metric_score"] == pytest.approx(0.42)

    def test_train_initial_score_none_when_no_root_node(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["load_nodes"].return_value = []
        result = optimize(dataset="data.csv", prompt="p")
        assert result["train"]["initial_metric_score"] is None

    def test_test_initial_score_present(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert result["test"]["initial_metric_score"] == pytest.approx(0.8)

    def test_evaluate_on_test_set_called_twice_when_prompts_differ(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["search"].return_value = ("Different prompt", _node(), 0.05, [], False)
        optimize(dataset="data.csv", prompt="original")
        assert mocks["eval"].call_count == 2

    def test_evaluate_on_test_set_called_once_when_prompts_same(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["search"].return_value = ("same", _node(), 0.05, [], False)
        optimize(dataset="data.csv", prompt="same")
        assert mocks["eval"].call_count == 1

    def test_failed_branches_absent_when_none(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert "failed_branches" not in result

    def test_failed_branches_present_when_search_returns_failures(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["search"].return_value = (
            "prompt",
            _node(),
            0.01,
            [("node_0", "some error")],
            False,
        )
        result = optimize(dataset="data.csv", prompt="p")
        assert "failed_branches" in result
        assert result["failed_branches"][0]["parent_node_id"] == "node_0"

    def test_best_metric_score_zero_when_no_best_node(
        self, mocks: dict[str, Any]
    ) -> None:
        mocks["search"].return_value = ("original", None, 0.0, [], False)
        result = optimize(dataset="data.csv", prompt="original")
        assert result["train"]["best_metric_score"] == 0.0


# ---------------------------------------------------------------------------
# on_progress replaces verbose
# ---------------------------------------------------------------------------


class TestOnProgressReplacesVerbose:
    def test_verbose_param_no_longer_accepted(self, mocks: dict[str, Any]) -> None:
        with pytest.raises(TypeError, match="verbose"):
            optimize(dataset="data.csv", prompt="p", verbose=False)  # type: ignore[call-arg]

    def test_optimize_emits_run_start_event(self, mocks: dict[str, Any]) -> None:
        from xape.tree.progress import ProgressEvent

        events: list[ProgressEvent] = []
        optimize(dataset="data.csv", prompt="p", on_progress=events.append)
        run_start = [e for e in events if e.event_type == "run_start"]
        assert len(run_start) == 1
        assert run_start[0].preset == "standard"
        assert run_start[0].dataset == "data.csv"
        assert run_start[0].train_count == len(_TRAIN)
        assert run_start[0].test_count == len(_TEST)

    def test_run_start_carries_model_budget_run_id(
        self, mocks: dict[str, Any]
    ) -> None:
        from xape.tree.progress import ProgressEvent

        events: list[ProgressEvent] = []
        optimize(
            dataset="data.csv",
            prompt="p",
            model="gpt-4o",
            budget=7.5,
            on_progress=events.append,
        )
        run_start = [e for e in events if e.event_type == "run_start"][0]
        assert run_start.model == "gpt-4o"
        assert run_start.budget == 7.5
        assert run_start.run_id is not None

    def test_optimize_emits_warning_for_each_failed_branch(
        self, mocks: dict[str, Any]
    ) -> None:
        from xape.tree.progress import ProgressEvent

        mocks["search"].return_value = (
            "prompt",
            _node(),
            0.01,
            [("node_0", "boom"), ("node_1", "crash")],
            False,
        )
        events: list[ProgressEvent] = []
        optimize(dataset="data.csv", prompt="p", on_progress=events.append)
        warnings = [e for e in events if e.event_type == "warning"]
        assert len(warnings) == 2
        messages = [w.message or "" for w in warnings]
        assert any("node_0" in m for m in messages)
        assert any("node_1" in m for m in messages)

    def test_optimize_emits_evaluating_test_event(
        self, mocks: dict[str, Any]
    ) -> None:
        from xape.tree.progress import ProgressEvent

        events: list[ProgressEvent] = []
        optimize(dataset="data.csv", prompt="p", on_progress=events.append)
        et = [e for e in events if e.event_type == "evaluating_test"]
        assert len(et) == 1

    def test_no_on_progress_runs_silently(self, mocks: dict[str, Any]) -> None:
        result = optimize(dataset="data.csv", prompt="p")
        assert result["best_prompt"] == "Improved prompt"
