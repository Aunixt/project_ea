"""RRT-Connect with visible approach sampling and adaptive Pure Pursuit."""
from ..rrt_adaptive import AdaptivePursuit, Parameters
from ..rrt_connect import rrt_connect


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed, adaptive=parameters.adaptive_sampling,
                       guided=parameters.adaptive_sampling)
    return AdaptivePursuit(scene, parameters, path), path
