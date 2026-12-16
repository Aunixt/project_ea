"""Local DWA with the original weight-based trace names."""
from .parameters import Parameters
from .planner import DWA


def build(scene, parameters, seed):
    return DWA(scene, parameters), None


def trace_tag(parameters, seed):
    return f"w{parameters.obstacle_weight:g}"
