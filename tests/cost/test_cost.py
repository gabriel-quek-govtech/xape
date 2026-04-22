import pytest

from xape.cost.pricing import ModelPrice, get_price
from xape.cost.tracker import CostTracker


class TestPricingTable:
    @pytest.mark.parametrize(
        "model, input_per_million, output_per_million",
        [
            ("gemini-2.5-pro", 1.25, 10.0),
            ("gpt-4o", 2.50, 10.0),
            ("gpt-4o-mini", 0.15, 0.60),
        ],
    )
    def test_known_model_prices(
        self, model: str, input_per_million: float, output_per_million: float
    ) -> None:
        price = get_price(model)
        assert isinstance(price, ModelPrice)
        assert price.input_per_million == input_per_million
        assert price.output_per_million == output_per_million

    def test_unknown_model_raises_key_error(self) -> None:
        with pytest.raises(KeyError):
            get_price("unknown-model-xyz")


class TestCostTracker:
    def test_new_tracker_starts_at_zero(self) -> None:
        tracker = CostTracker()
        assert tracker.total_cost_usd == 0.0

    @pytest.mark.parametrize(
        "model, input_tokens, output_tokens, expected_usd",
        [
            ("gemini-2.5-pro", 1_000_000, 0, 1.25),
            ("gemini-2.5-pro", 0, 1_000_000, 10.0),
            ("gemini-2.5-pro", 1_000_000, 1_000_000, 11.25),
            ("gemini-2.5-pro", 500_000, 0, 0.625),
            ("gpt-4o", 1_000_000, 0, 2.50),
        ],
    )
    def test_add_cost_computes_correctly(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        expected_usd: float,
    ) -> None:
        tracker = CostTracker()
        tracker.add_cost(
            tracker.compute_cost(model, input_tokens=input_tokens, output_tokens=output_tokens)
        )
        assert tracker.total_cost_usd == pytest.approx(expected_usd)

    def test_multiple_add_cost_calls_accumulate(self) -> None:
        tracker = CostTracker()
        tracker.add_cost(tracker.compute_cost("gemini-2.5-pro", input_tokens=1_000_000, output_tokens=0))
        tracker.add_cost(tracker.compute_cost("gemini-2.5-pro", input_tokens=1_000_000, output_tokens=0))
        assert tracker.total_cost_usd == pytest.approx(2.50)

    def test_different_models_accumulate(self) -> None:
        tracker = CostTracker()
        tracker.add_cost(tracker.compute_cost("gemini-2.5-pro", input_tokens=1_000_000, output_tokens=0))
        tracker.add_cost(tracker.compute_cost("gpt-4o", input_tokens=1_000_000, output_tokens=0))
        assert tracker.total_cost_usd == pytest.approx(3.75)

    def test_unknown_model_raises_key_error(self) -> None:
        tracker = CostTracker()
        with pytest.raises(KeyError):
            tracker.compute_cost("unknown-model-xyz", input_tokens=100, output_tokens=100)

    def test_unknown_model_does_not_modify_total(self) -> None:
        tracker = CostTracker()
        tracker.add_cost(tracker.compute_cost("gemini-2.5-pro", input_tokens=1_000_000, output_tokens=0))
        with pytest.raises(KeyError):
            tracker.compute_cost("unknown-model-xyz", input_tokens=100, output_tokens=100)
        assert tracker.total_cost_usd == pytest.approx(1.25)
