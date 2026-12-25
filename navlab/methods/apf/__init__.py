from .parameters import Parameters
from .planner import APF


def build(scene, parameters, seed):
    return APF(scene, parameters), None


def trace_tag(parameters, seed):
    return f"k{parameters.k_rep:g}_s{seed}"
