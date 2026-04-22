from typing import Any

import pytest

from xape.phases.evaluator import evaluate


class TestEvaluate:
    def test_returns_metric_result(self) -> None:
        result = evaluate(["a", "b"], ["a", "c"], lambda outputs, truth: 0.75)
        assert result == 0.75

    def test_passes_arguments_in_correct_order(self) -> None:
        captured = []

        def capturing_metric(truth: list[Any], outputs: list[Any]) -> float:
            captured.append((truth, outputs))
            return 1.0

        system_outputs = ["pred1", "pred2"]
        ground_truth = ["true1", "true2"]
        evaluate(system_outputs, ground_truth, capturing_metric)

        assert captured[0][0] is ground_truth
        assert captured[0][1] is system_outputs

    def test_works_with_named_function(self) -> None:
        def my_metric(outputs: list[Any], truth: list[Any]) -> float:
            return 0.5

        result = evaluate(["x"], ["y"], my_metric)
        assert result == 0.5

    @pytest.mark.parametrize("score", [0.0, 1.0])
    def test_boundary_scores_passed_through(self, score: float) -> None:
        result = evaluate(["a"], ["a"], lambda outputs, truth: score)
        assert result == score

    def test_preprocessor_applied_before_metric(self) -> None:
        captured: list[Any] = []

        def capturing_metric(truth: list[Any], outputs: list[Any]) -> float:
            captured.append(outputs)
            return 1.0

        evaluate(
            ["raw1", "raw2"],
            ["t1", "t2"],
            capturing_metric,
            preprocessor=lambda outputs: [o.upper() for o in outputs],
        )

        assert captured[0] == ["RAW1", "RAW2"]

    def test_preprocessor_none_is_ignored(self) -> None:
        captured: list[Any] = []

        def capturing_metric(truth: list[Any], outputs: list[Any]) -> float:
            captured.append(outputs)
            return 1.0

        evaluate(["x", "y"], ["t1", "t2"], capturing_metric, preprocessor=None)

        assert captured[0] == ["x", "y"]
