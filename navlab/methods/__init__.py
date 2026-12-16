"""Each public module defines Parameters and build(scene, parameters, seed)."""
from importlib import import_module
from pathlib import Path


class PlanningFailure(ValueError):
    """An expected planning failure that should be recorded as an episode."""


def discover(folder):
    """Discover method packages and old single-file plugins without importing them."""
    names = {p.parent.name for p in folder.glob("*/__init__.py")}
    names.update(p.stem for p in folder.glob("*.py"))
    return tuple(sorted(name for name in names if name.isidentifier() and not name.startswith("_")))


METHODS = discover(Path(__file__).parent)


def load_method(name):
    # Load only the selected controller. An unfinished plugin must not break others.
    if name not in METHODS:
        raise ValueError(f"Unknown planning method: {name}")
    return import_module(f".{name}", __name__)
