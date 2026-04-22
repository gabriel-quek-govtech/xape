"""Named Config presets: basic, standard, complete."""

from xape.config.base import Config

basic = Config(
    max_depth=5,
    max_nodes=5,
    budget=5.0,
    n_tolerance=2,
    max_branching_factor=1,
    case_level_analysis=False,
)

standard = Config(
    max_depth=5,
    max_nodes=20,
    budget=20.0,
    n_tolerance=2,
    max_branching_factor=2,
    case_level_analysis=True,
)

complete = Config(
    max_depth=6,
    max_nodes=50,
    budget=100.0,
    n_tolerance=3,
    max_branching_factor=2,
    case_level_analysis=True,
)
