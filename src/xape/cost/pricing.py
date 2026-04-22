from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float   # USD per 1M input tokens
    output_per_million: float  # USD per 1M output tokens


_PRICING_TABLE: dict[str, ModelPrice] = {
    "gemini-2.5-pro": ModelPrice(input_per_million=1.25, output_per_million=10.0),
    "gpt-4o":         ModelPrice(input_per_million=2.50, output_per_million=10.0),
    "gpt-4o-mini":    ModelPrice(input_per_million=0.15, output_per_million=0.60),
}


def get_price(model: str) -> ModelPrice:
    if model not in _PRICING_TABLE:
        supported = ", ".join(sorted(_PRICING_TABLE))
        raise KeyError(
            f"Unknown model {model!r}. Supported models: {supported}"
        )
    return _PRICING_TABLE[model]
