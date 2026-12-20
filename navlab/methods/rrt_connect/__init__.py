"""RRT-Connect path followed by a Pure Pursuit controller."""
from .parameters import RRTParameters as Parameters
from .planner import rrt_connect
from .tracker import PurePursuit


def build(scene, parameters, seed, *, shared_path=None):
    path = rrt_connect(scene, parameters, seed=seed) if shared_path is None else shared_path
    return PurePursuit(scene, parameters, path), path
