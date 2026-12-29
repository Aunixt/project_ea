"""Online guidance. Only ScanDriver talks to the simulated sensor."""
from time import perf_counter
import math

import numpy as np

from .._point_cloud import limit_command
from .mapping import GridSpace, ScanMap
from .search import FrontierSearch


class Explorer:
    """Ground-truth-free decision state; the scan is its sole obstacle input."""

    def __init__(self, goal, parameters, seed, controller):
        self.p = parameters
        self.grid = ScanMap(parameters.beams, parameters.range_m, parameters.cell)
        self.search = FrontierSearch(goal, seed, parameters.max_iterations, parameters.policy)
        self.controller = controller
        self.route = None
        self.history = []
        self.events = []
        self.avoid = []
        self.tick = 0
        self.retry = 0
        self.mapping_ms = []
        self.search_ms = []

    def _need_route(self, state):
        if self.tick < self.retry:
            return None
        if self.route is None:
            return "initial" if not self.tick else "retry"
        position = state[:2]
        # Detect crawling on a poor guide early, but allow a full in-place turn.
        if len(self.history) >= 15 and self.p.policy != "basic":
            recent = np.array(self.history[-15:])
            motion = np.linalg.norm(recent[:, :2] - position, axis=1)
            if motion.max() < .18 and np.cos(recent[:, 2] - state[2]).min() > .98:
                self.history.clear()
                self.avoid.append(self.route.points[-1])
                return "stall"
        if len(self.history) >= 35:
            if max(math.dist(position, old[:2]) for old in self.history[-35:]) < .24:
                self.history.clear()
                self.avoid.append(self.route.points[-1])
                return "stall"
        if self.tick % 4:
            return None
        guide = self.controller.poses[self.controller.index:, :2]
        if self.grid.first_hit.max() >= self.tick - 3:
            space = GridSpace(self.grid.distances(), self.grid.cell)
            ij = np.floor(guide / self.grid.cell).astype(int)
            if not np.all(space.allowed[ij[:, 0], ij[:, 1]]):
                return "blocked"
        if not self.route.terminal:
            # Short scans cannot afford a 2 m lookahead.
            fraction = .55 if self.p.policy == "steady" else .4
            if len(guide) * .08 < min(self.p.refresh_m, fraction * self.p.range_m):
                return "extend"
        return None

    def step(self, state, previous, points):
        start = perf_counter()
        self.grid.update(state, points, self.tick)
        mapped = perf_counter()
        self.mapping_ms.append((mapped-start)*1000)
        reason = self._need_route(state)
        if reason:
            plan = self.search.plan(self.grid, state[:2], self.avoid[-5:], heading=state[2])
            if plan is not None:
                self.route = plan
                self.controller.set_path(plan.points)
                self.events.append((self.tick, reason, plan))
                self.retry = self.tick + 5
            else:
                if reason != "extend":
                    self.route = None
                self.retry = self.tick + 5
        self.search_ms.append((perf_counter()-mapped)*1000)
        self.history.append(state.copy())
        self.tick += 1
        return self._drive(state, previous, points)

    def _drive(self, state, previous, points):
        if self.route is None:
            return limit_command(np.zeros(2), previous)
        return self.controller.command_from_points(state, previous, points)

    def navigation_metrics(self):
        return dict(rrt_queries=self.search.queries, rrt_failures=self.search.failures,
                    rrt_iterations=self.search.iterations,
                    routes=len(self.events),
                    frontiers=sum(not r.terminal for _, _, r in self.events),
                    recoveries=sum(reason == "stall" for _, reason, _ in self.events),
                    known_fraction=np.count_nonzero(self.grid.cells)/self.grid.cells.size)

    def navigation_trace(self):
        return dict(first_seen=self.grid.first_seen, first_hit=self.grid.first_hit,
                    map_ms=np.array(self.mapping_ms), search_ms=np.array(self.search_ms),
                    route_ticks=np.array([t for t, _, _ in self.events], dtype=int),
                    route_reasons=np.array([reason for _, reason, _ in self.events], dtype=str),
                    route_terminal=np.array([r.terminal for _, _, r in self.events], dtype=bool),
                    frontiers=np.array([r.frontier if r.frontier is not None else [-1., -1.]
                                        for _, _, r in self.events]).reshape(-1, 2),
                    **{f"route_{t}": r.points for t, _, r in self.events})


class ScanDriver:
    """One sensor read per tick, shared by occupancy mapping and EXACT-MPPI."""

    def __init__(self, sensor, agent):
        self.sensor, self.agent = sensor, agent

    def prepare_backend(self):
        self.agent.controller.prepare_backend()

    @property
    def path(self):
        return self.agent.route.points if self.agent.route is not None else np.empty((0, 2))

    @property
    def no_safe_steps(self):
        return self.agent.controller.no_safe_steps

    def decide(self, state, previous, observation=None):
        if observation is not None and observation.obstacles:
            raise ValueError("Only static scenes are supported")
        return self.agent.step(state, previous, self.sensor.points(state))

    def navigation_metrics(self):
        return self.agent.navigation_metrics()

    def navigation_trace(self):
        return self.agent.navigation_trace()
