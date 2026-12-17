"""Time-cost choice between yielding and committing a new RRT guide."""
from dataclasses import dataclass
import math

import numpy as np

from ...environment.worlds import DT
from ..rrt_connect import rrt_connect
from ..rrt_online import Online, Parameters as Fixed


@dataclass(frozen=True)
class Parameters(Fixed):
    wait_seconds: float = 1.
    max_wait: float = 7.
    route_speed: float = .85
    switch_penalty: float = .6

    def __post_init__(self):
        super().__post_init__()
        if not self.wait_seconds <= self.max_wait < math.inf:
            raise ValueError("max_wait must be finite and at least wait_seconds")
        if not 0 < self.route_speed <= 1 or not 0 <= self.switch_penalty < math.inf:
            raise ValueError("Invalid route_speed or switch_penalty")


def exit_delay(delta, velocity, radius):
    """Last exit from the union of clearance discs around local guide samples."""
    v2 = velocity @ velocity
    if v2 < .05**2:
        return math.inf
    b = delta @ velocity
    disc = b*b-v2*((delta*delta).sum(axis=1)-radius**2)
    valid = disc >= 0
    return float(((b[valid]+np.sqrt(disc[valid]))/v2).max(initial=0.))


class CostAware(Online):
    def __init__(self, *args):
        super().__init__(*args)
        self.comparisons = []

    def _blocked(self, position, obstacles):
        self.delay = 0.
        return super()._blocked(position, obstacles)

    def _conflict(self, delta, velocity, radius):
        self.delay = max(self.delay, exit_delay(delta, velocity, radius))

    def _should_search(self, now, stopped, later):
        if self.wait_since is None:
            return False
        since = self.stopped_since if stopped else self.wait_since
        elapsed = now-since
        return (elapsed+1e-9 >= self.options.wait_seconds and
                (stopped or later or elapsed >= self.options.max_wait))

    def _accept(self, path, reason):
        if reason != "blocked":
            return True
        p = self.options
        since = self.stopped_since if self.stopped_since is not None else self.wait_since
        elapsed = self.tick*DT-since
        # A stationary disc has no observable departure time. Increase the
        # cost of continued waiting with elapsed occupancy, then cap patience.
        delay = self.delay if math.isfinite(self.delay) else 2*elapsed
        remaining = math.dist(path[0], self.path[self.progress])+self.arc[-1]-self.arc[self.progress]
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        wait = delay+remaining/p.route_speed
        detour = length/p.route_speed+p.switch_penalty
        take = bool(detour < wait or elapsed+1e-9 >= p.max_wait)
        self.comparisons.append((self.tick, wait, detour, take))
        return take

    def navigation_trace(self):
        return dict(super().navigation_trace(),
                    cost_choices=np.asarray(self.comparisons, float).reshape(-1, 4))

    def navigation_metrics(self):
        return dict(super().navigation_metrics(), deferred_routes=sum(not c[-1] for c in self.comparisons))


def build(scene, parameters, seed):
    seed = scene.seed if seed is None else seed
    path = rrt_connect(scene, parameters, seed, adaptive=True, guided=True)
    return CostAware(scene, parameters, path, seed), path
