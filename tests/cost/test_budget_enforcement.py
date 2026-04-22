import pytest

from xape.cost.tracker import BudgetExceededError, CostTracker


class TestAssertCanAfford:
    def test_no_budget_is_noop(self) -> None:
        tracker = CostTracker()
        tracker.assert_can_afford(1_000_000.0)  # should not raise

    @pytest.mark.parametrize(
        "budget_usd, model, input_tokens, output_tokens, estimated_usd",
        [
            (10.0, None, 0, 0, 5.00),  # within budget, no prior spend
            (10.0, None, 0, 0, 10.00),  # exactly equal — boundary
            (
                10.0,
                "gpt-4o",
                1_000_000,
                0,
                7.50,
            ),  # after $2.50 spend, exactly met
        ],
    )
    def test_assert_can_afford_passes(
        self,
        budget_usd: float,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        estimated_usd: float,
    ) -> None:
        tracker = CostTracker(budget_usd=budget_usd)
        if model:
            tracker.add_cost(
                tracker.compute_cost(model, input_tokens=input_tokens, output_tokens=output_tokens)
            )
        tracker.assert_can_afford(estimated_usd)  # should not raise

    @pytest.mark.parametrize(
        "budget_usd, model, input_tokens, output_tokens, estimated_usd",
        [
            (10.0, None, 0, 0, 10.01),  # 1¢ over, no prior spend
            (
                10.0,
                "gpt-4o",
                1_000_000,
                0,
                7.51,
            ),  # after $2.50 spend, over by 1¢
            (2.50, "gpt-4o", 1_000_000, 0, 0.01),  # budget fully exhausted
        ],
    )
    def test_assert_can_afford_raises(
        self,
        budget_usd: float,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        estimated_usd: float,
    ) -> None:
        tracker = CostTracker(budget_usd=budget_usd)
        if model:
            tracker.add_cost(
                tracker.compute_cost(model, input_tokens=input_tokens, output_tokens=output_tokens)
            )
        with pytest.raises(BudgetExceededError):
            tracker.assert_can_afford(estimated_usd)

    def test_error_message_includes_projected_and_budget(self) -> None:
        tracker = CostTracker(budget_usd=5.0)
        tracker.add_cost(
            tracker.compute_cost("gpt-4o-mini", input_tokens=1_000_000, output_tokens=0)
        )  # $0.15
        with pytest.raises(BudgetExceededError, match=r"\$5\."):
            tracker.assert_can_afford(5.0)  # 0.15 + 5.0 = 5.15 > 5.0
