"""A common observation boundary for the course planner/controller cross."""
from dataclasses import asdict, dataclass

import numpy as np

from .._lidar import StaticLidar
from ..frontier_mppi import Explorer, ScanDriver, Parameters as Exploration
from .astar import AStarSearch
from .local import ScanDWA, DWAParameters


@dataclass(frozen=True)
class Parameters(Exploration):
    route_search: str = "astar"
    local_control: str = "dwa"
    dwa_horizon: float = 3.
    dwa_path_weight: float = 0.
    apf_profile: str = "base"

    def __post_init__(self):
        super().__post_init__()
        valid = dict(none=("apf", "wall", "dwa"), astar=("dwa", "mppi", "apf", "virtual"),
                     rrt=("dwa", "mppi", "apf"))
        if self.local_control not in valid.get(self.route_search, ()):
            raise ValueError("Invalid planner / local controller combination")
        if self.local_control != "dwa" and (self.dwa_horizon != 3. or self.dwa_path_weight):
            raise ValueError("DWA overrides require DWA control")
        if self.route_search == "none" and self.dwa_path_weight:
            raise ValueError("Path penalty requires a guide")
        if self.apf_profile not in ("base", "slow") or (
                self.apf_profile == "slow" and
                (self.route_search == "none" or self.local_control != "apf")):
            raise ValueError("The slow APF profile needs continuous route guidance")
        self.dwa()

    def dwa(self):
        return DWAParameters(horizon=self.dwa_horizon, path_weight=self.dwa_path_weight)

    def dict(self):
        if self.local_control == "mppi":
            config = self.local().dict()
            config["guidance"] = self.route_search
        elif self.local_control == "dwa":
            config = self.dwa().dict()
        else:
            from .forces import force_parameters
            config = asdict(force_parameters(self.local_control, self.apf_profile))
            if self.apf_profile == "slow":
                config.update(slow_gap_m=.1, slow_gain=2., slow_min_speed=.12)
            if self.route_search != "none":
                config.update(guide_force_cap_m=8.5, lookahead_samples=44)
            if self.local_control == "wall":
                config.update(loop_min_travel_m=4., loop_return_m=.35)
        return {**asdict(self), "controller": config}


class CrossExplorer(Explorer):
    def __init__(self, goal, parameters, seed, controller):
        super().__init__(goal, parameters, seed, controller)
        if parameters.route_search == "astar":
            self.search = AStarSearch(goal, seed, parameters.max_iterations, parameters.policy)
        self.direct = parameters.route_search == "none"
        self.wait_for_stall = parameters.local_control == "virtual"
        self.trigger_tick = -1

    def step(self, state, previous, points):
        if self.wait_for_stall and self.controller.stuck(state, points):
            self.wait_for_stall = False
            self.trigger_tick = self.tick
        return super().step(state, previous, points)

    def _need_route(self, state):
        if self.direct or self.wait_for_stall:
            return None
        if self.trigger_tick == self.tick:
            return "recovery"
        return super()._need_route(state)

    def _drive(self, state, previous, points):
        if self.direct or self.wait_for_stall:
            return self.controller.command_from_points(state, previous, points)
        return super()._drive(state, previous, points)

    def navigation_metrics(self):
        info = super().navigation_metrics()
        for name in ("queries", "failures", "iterations"):
            info["search_"+name] = info.pop("rrt_"+name)
        info["trigger_tick"] = self.trigger_tick
        info["wall_entries"] = getattr(self.controller, "triggers", 0)
        return info

    def navigation_trace(self):
        trace = super().navigation_trace()
        if hasattr(self.controller, "counts"):
            trace["dwa_counts"] = np.asarray(self.controller.counts, dtype=int).reshape(-1, 3)
        if hasattr(self.controller, "targets"):
            trace["force_targets"] = np.asarray(self.controller.targets).reshape(-1, 2)
            trace["force_modes"] = np.asarray(self.controller.modes, dtype=str)
        return trace


def build(scene, parameters, seed):
    if scene.kind not in ("random", "u_shape", "narrow", "open", "trap", "slalom", "detour",
                          "fork_top", "fork_middle", "fork_bottom"):
        raise ValueError("Only static lidar experiments are supported")
    # No local controller or graph search receives scene or obstacle geometry.
    sensor = StaticLidar(scene.rectangles, parameters.beams, parameters.range_m)
    goal = np.asarray(scene.goal[:2], float)
    if parameters.local_control == "dwa":
        local = ScanDWA(goal, parameters.dwa())
    elif parameters.local_control == "mppi":
        from ..exact_mppi.planner import make_controller
        local = make_controller(parameters.local(), seed, np.asarray([scene.start[:2]]))
    else:
        from .forces import build_force
        local = build_force(goal, parameters)
    return ScanDriver(sensor, CrossExplorer(goal, parameters, seed, local)), None


def trace_tag(parameters, seed):
    suffix = ""
    if parameters.dwa_path_weight or parameters.dwa_horizon != 3.:
        suffix = f"_h{parameters.dwa_horizon:g}_w{parameters.dwa_path_weight:g}"
    if parameters.apf_profile != "base":
        suffix = "_"+parameters.apf_profile
    return f"{parameters.route_search}_{parameters.local_control}_{parameters.policy}_s{seed}{suffix}"
