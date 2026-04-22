from dataclasses import dataclass


@dataclass
class Config:
    max_depth: int
    max_nodes: int
    budget: float
    n_tolerance: int
    max_branching_factor: int
    case_level_analysis: bool
    max_concurrency: int = 100
    max_records: int = 10000

    def __post_init__(self) -> None:
        _POSITIVE_INT_FIELDS = (
            "max_depth",
            "max_nodes",
            "n_tolerance",
            "max_branching_factor",
            "max_concurrency",
            "max_records",
        )
        for name in _POSITIVE_INT_FIELDS:
            value = getattr(self, name)
            # bool is a subclass of int in Python, so reject it explicitly
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be an int, got {type(value).__name__!r}"
                )
            if value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, got {value}"
                )

        if not isinstance(self.budget, (int, float)) or isinstance(self.budget, bool):
            raise TypeError(
                f"budget must be a number, got {type(self.budget).__name__!r}"
            )
        if self.budget <= 0:
            raise ValueError(f"budget must be positive, got {self.budget}")

        if not isinstance(self.case_level_analysis, bool):
            raise TypeError(
                f"case_level_analysis must be a bool, got {type(self.case_level_analysis).__name__!r}"
            )
