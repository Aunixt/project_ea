"""NeuPAN with the existing assignment-A circle checkpoint (static scenes)."""
from .parameters import Parameters
from .planner import build


def trace_tag(parameters, seed):
    return f"s{seed}" if parameters.guidance == "direct" else f"{parameters.guidance}_s{seed}"
