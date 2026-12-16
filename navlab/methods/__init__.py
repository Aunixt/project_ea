"""Each public module defines Parameters and build(scene, parameters, seed)."""
from importlib import import_module
from pathlib import Path


class PlanningFailure(ValueError):
    """An expected planning failure that should be recorded as an episode."""


METHODS = tuple(sorted(
    path.stem for path in Path(__file__).parent.glob("*.py")
    if path.stem.isidentifier() and not path.stem.startswith("_")
))


def load_method(name):
    # Load only the selected controller. An unfinished plugin must not break others.
    if name not in METHODS:
        raise ValueError(f"Unknown planning method: {name}")
    return import_module(f".{name}", __name__)
