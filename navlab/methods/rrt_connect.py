"""RRT-Connect path followed by a Pure Pursuit controller."""
from ..rrt_connect import PurePursuit, RRTParameters as Parameters, rrt_connect


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed=seed)
    return PurePursuit(scene, parameters, path), path
