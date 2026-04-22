from xape.cost.pricing import get_price


class BudgetExceededError(Exception):
    pass


class CostTracker:
    def __init__(self, *, budget_usd: float | None = None) -> None:
        self._total_usd: float = 0.0
        self._budget_usd: float | None = budget_usd

    def compute_cost(self, model: str, *, input_tokens: int, output_tokens: int) -> float:
        price = get_price(model)  # raises KeyError for unknown models
        return (
            input_tokens * price.input_per_million
            + output_tokens * price.output_per_million
        ) / 1_000_000.0

    def add_cost(self, cost_usd: float) -> None:
        self._total_usd += cost_usd

    def assert_can_afford(self, estimated_usd: float) -> None:
        if self._budget_usd is None:
            return
        projected = self._total_usd + estimated_usd
        if projected > self._budget_usd:
            raise BudgetExceededError(
                f"Projected cost ${projected:.2f} exceeds budget ${self._budget_usd:.2f}"
            )

    @property
    def total_cost_usd(self) -> float:
        return self._total_usd
