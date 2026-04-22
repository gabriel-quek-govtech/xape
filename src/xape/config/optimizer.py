"""Configuration for the optimizer LLM used in Phase 3 and Phase 4."""

from dataclasses import dataclass


@dataclass
class OptimizerConfig:
    """Configuration for the optimizer LLM.

    The optimizer LLM is used for error analysis (Phase 3) and prompt
    enhancement (Phase 4). It is separate from the task LLM being optimized.

    Attributes
    ----------
    model
        The model name (e.g., "gpt-4o", "gpt-4o-mini").
    api_key
        The OpenAI API key. If None, read from the OPENAI_API_KEY
        environment variable.
    base_url
        Optional custom API endpoint (e.g., for Azure OpenAI). If None,
        defaults to OpenAI's standard endpoint.
    max_errors_per_analysis
        Maximum number of error records to include in Phase 3 analysis.
        If None, no cap is applied. If set to a positive integer, error
        records will be randomly sampled to this limit to prevent exceeding
        the model's context window. Default is 1000.
    batch_size
        Number of error records per batch for case-level analysis in Phase 3.
        Default is 100.
    seed
        Random seed for reproducible error sampling in Phase 3 analysis.
        If None, sampling is non-deterministic. Default is None.
    """

    model: str
    api_key: str | None = None
    base_url: str | None = None
    max_errors_per_analysis: int | None = 1000
    batch_size: int = 100
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_errors_per_analysis is not None:
            if not isinstance(self.max_errors_per_analysis, int) or isinstance(
                self.max_errors_per_analysis, bool
            ):
                raise TypeError(
                    f"max_errors_per_analysis must be an int or None, got {type(self.max_errors_per_analysis).__name__!r}"
                )
            if self.max_errors_per_analysis <= 0:
                raise ValueError(
                    f"max_errors_per_analysis must be positive, got {self.max_errors_per_analysis}"
                )

        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool):
            raise TypeError(
                f"batch_size must be an int, got {type(self.batch_size).__name__!r}"
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")

        if self.seed is not None:
            if not isinstance(self.seed, int) or isinstance(self.seed, bool):
                raise TypeError(
                    f"seed must be an int or None, got {type(self.seed).__name__!r}"
                )
