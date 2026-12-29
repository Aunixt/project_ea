"""Accumulated lidar grid, frontier subgoals, RRT-Connect and EXACT-MPPI."""
import numpy as np

from .._lidar import StaticLidar
from .parameters import Parameters
from .planner import Explorer, ScanDriver


def build(scene, parameters, seed):
    from ..exact_mppi.planner import make_controller

    if scene.kind not in ("random", "narrow", "u_shape", "open", "slalom", "trap", "detour",
                          "fork_top", "fork_middle", "fork_bottom"):
        raise ValueError("Use a static scene")
    # Only this sensor adapter sees the map. There is no oracle RRT at startup.
    sensor = StaticLidar(scene.rectangles, parameters.beams, parameters.range_m)
    initial = np.asarray([scene.start[:2]])
    local = make_controller(parameters.local(), seed, initial)
    agent = Explorer(scene.goal[:2], parameters, seed, local)
    return ScanDriver(sensor, agent), None
