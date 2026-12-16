"""A* guidance with the same DWA implementation and parameters."""
from ...environment.worlds import astar
from ..dwa import DWA, Parameters, trace_tag


def build(scene, parameters, seed):
    path = astar(scene)
    return DWA(scene, parameters, path), path
