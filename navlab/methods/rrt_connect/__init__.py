"""RRT-Connect path followed by a Pure Pursuit controller."""
from .parameters import RRTParameters as Parameters
from .planner import rrt_connect
from .tracker import PurePursuit


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed=seed)
    return PurePursuit(scene, parameters, path), path
