"""A* guidance using the new DWA from the DWA branch."""
from ...environment.worlds import astar
from ..dwa_v2 import DWA, Parameters


def build(scene, parameters, seed):
    path = astar(scene)
    return DWA(scene, parameters, path), path
