"""A* guidance with the same DWA implementation and parameters."""
from ..planners import DWA, Parameters
from ..worlds import astar
from .dwa import trace_tag


def build(scene, parameters, seed):
    path = astar(scene)
    return DWA(scene, parameters, path), path
