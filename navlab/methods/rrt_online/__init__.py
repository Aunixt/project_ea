"""Observation-driven yielding and replanning on top of predictive DWA."""
from dataclasses import dataclass, field, replace
import math

import numpy as np

from ...environment.swept_disc import SweptDisc
from ...environment.worlds import DT, RADIUS, clearance
from .. import PlanningFailure
from ..rrt_connect import rrt_connect
from ..dwa import Parameters as LocalParameters
from ..rrt_connect.parameters import RRTParameters
from .motion import MotionDWA, dense_path, predicted_clearance


@dataclass(frozen=True)
class Parameters(RRTParameters):
    local: LocalParameters = field(default_factory=lambda: LocalParameters(horizon=2.0))
    motion: str = "predict"
    buffer_rate: float = 0.12
    wait_seconds: float = 2.5
    stall_seconds: float = 3.
    retry_seconds: float = 2.
    replan_iterations: int = 650

    def __post_init__(self):
        super().__post_init__()
        if self.motion != "predict":
            raise ValueError("Online replanning requires velocity prediction")
        if not math.isfinite(self.buffer_rate) or self.buffer_rate < 0:
            raise ValueError("buffer_rate must be nonnegative and finite")
        for value in (self.wait_seconds, self.stall_seconds, self.retry_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Wait, stall and retry intervals must be positive and finite")
        if type(self.replan_iterations) is not int or self.replan_iterations <= 0:
            raise ValueError("replan_iterations must be a positive integer")


def forecast_box(obstacle, seconds=1.):
    """Conservative AABB covering a disc from now to its extrapolated position."""
    x, y = obstacle.position
    dx, dy = (v*seconds for v in obstacle.velocity)
    diameter = 2*obstacle.radius
    return [x+dx/2, y+dy/2, abs(dx)+diameter, abs(dy)+diameter]


class Online(MotionDWA):
    def __init__(self, scene, parameters, path, seed):
        super().__init__(scene, parameters.local, path, parameters.motion,
                         buffer_rate=parameters.buffer_rate)
        self.options = parameters
        self.seed = seed
        self.static = SweptDisc(scene.rectangles, self.p.safety_margin)
        self._install(path)
        self.next_try = 0.
        self.failures = 0
        self.tick = 0
        self.wait_steps = []
        self.attempts = []
        self.routes = []

    def _install(self, path):
        self.path = dense_path(path)
        self.progress = 0
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]
        self.arc_length = self.arc
        self.tight = clearance(self.path, self.scene.rectangles) < .9
        self.wait_since = self.stopped_since = None
        self.last_arc = None

    def _blocked(self, position, obstacles):
        # Only yield at constrained sections of the route. Open-field
        # encounters remain the local predictor's responsibility.
        start = self.progress
        end = np.searchsorted(self.arc, self.arc[start]+3.5, side="right")
        points = self.path[start:end][self.tight[start:end]]
        if not len(points):
            return False, False, False
        points = points[np.linalg.norm(points-position, axis=1) <= 3.5]
        blocked = stopped = obstructed_later = False
        for obj in obstacles:
            delta = points - obj.position
            velocity = np.asarray(obj.velocity)
            radius = RADIUS+obj.radius+self.p.safety_margin+.1  # Half the guide spacing.
            # Test distance to the swept center segment, including stationary discs.
            t = np.clip((delta @ velocity)/max(velocity @ velocity, 1e-12), 0., .7)
            if np.any(np.linalg.norm(delta-t[:, None]*velocity, axis=1) <= radius):
                blocked = True
                self._conflict(delta, velocity, radius)
                if np.linalg.norm(velocity) < .05:
                    stopped = True
                # Skip a retry if the observed motion will soon clear the guide.
                if np.any(np.linalg.norm(delta-self.p.horizon*velocity, axis=1) <= radius):
                    obstructed_later = True
        return blocked, stopped, obstructed_later

    def _conflict(self, delta, velocity, radius):
        pass  # Hook for cost-aware controllers.

    def _accept(self, path, reason):
        return True

    def _should_search(self, now, stopped, later):
        parked = stopped and now-self.stopped_since >= self.options.wait_seconds
        prolonged = later and now-self.wait_since >= self.options.wait_seconds+self.options.stall_seconds
        return parked or prolonged

    def _brake(self, state, previous, observation):
        # Simulate reachable braking to rest, then hold for the prediction horizon.
        v, w = previous
        x, y, theta = state
        dv, dw = self.p.linear_acceleration*DT, self.p.angular_acceleration*DT
        track = []
        for i in range(max(math.ceil(v/dv), math.ceil(self.p.horizon/DT), 1)):
            v = max(0., v-dv)
            w = math.copysign(max(0., abs(w)-dw), w)
            if i == 0:
                action = np.array([v, w])
            nx, ny = x+v*DT*math.cos(theta), y+v*DT*math.sin(theta)
            if not self.static.clear((x, y), (nx, ny)):
                return None
            track.append((nx, ny))
            x, y, theta = nx, ny, theta+w*DT
        gap = predicted_clearance(state[:2], np.asarray([track]), observation, True,
                                  buffer_rate=self.buffer_rate)[0]
        return action if gap > self.p.safety_margin else None

    def _find_route(self, snapshot, parameters, seed):
        return rrt_connect(snapshot, parameters, seed, adaptive=True, guided=True)

    def _replan(self, state, obstacles, reason):
        # Keep the real scene unchanged. A failed query never destroys the old guide.
        boxes = [forecast_box(obj) for obj in obstacles]
        snapshot = replace(self.scene, start=state.tolist(),
                           rectangles=[*self.scene.rectangles, *boxes])
        p = replace(self.options, max_iterations=self.options.replan_iterations)
        seed = self.seed+len(self.attempts)+1
        try:
            path = self._find_route(snapshot, p, seed)
        except PlanningFailure:
            self.attempts.append((self.tick, reason, False))
            self.failures += 1
        else:
            accepted = self._accept(path, reason)
            self.attempts.append((self.tick, reason, accepted))
            if accepted:
                self.routes.append((self.tick, path))
                self._install(path)
            self.failures = 0
        backoff = 2**min(3, max(0, self.failures-1))
        self.next_try = self.tick*DT+self.options.retry_seconds*backoff

    def decide(self, state, previous, observation=None):
        # Yielding may bypass sampling for this step.
        self.candidate_counts = (0, 0, 0)
        now = self.tick*DT
        obstacles = observation.obstacles if observation is not None else ()
        # Synchronize before testing the door, including ticks on which
        # yielding bypasses DWA.target(). Use the same forward projection.
        distances = np.linalg.norm(self.path[self.progress:]-state[:2], axis=1)
        self.progress += int(np.argmin(distances))
        distance = self.arc[self.progress]
        if self.last_arc is None or distance-self.last_arc >= .2:
            self.last_arc, self.last_motion = distance, now
        blocked, stopped, obstructed_later = self._blocked(state[:2], obstacles)
        # Approaching the doorway does not count as being parked there.
        # Keep a separate upper bound for a slow or oscillating obstruction.
        if not stopped:
            self.stopped_since = None
        elif self.stopped_since is None:
            self.stopped_since = now
        if blocked:
            if self.wait_since is None:
                self.wait_since = now
        else:
            if self.wait_since is not None:
                self.failures = 0
                self.next_try = now
                self.last_motion = now
            self.wait_since = None
        reason = None
        if self._should_search(now, stopped, obstructed_later):
            reason = "blocked"
        elif not blocked and now-self.last_motion >= self.options.stall_seconds:
            reason = "stalled"
        if reason and now+1e-9 >= self.next_try and math.dist(state[:2], self.scene.goal[:2]) >= .3:
            self._replan(state, obstacles, reason)
        action = None
        if self.wait_since is not None:
            action = self._brake(state, previous, observation)
            if action is not None:
                self.wait_steps.append(self.tick)
        if action is None:
            action = super().decide(state, previous, observation)
        self.tick += 1
        return action

    def navigation_metrics(self):
        return dict(wait_s=round(len(self.wait_steps)*DT, 6), replan_attempts=len(self.attempts),
                    replan_successes=len(self.routes))

    def navigation_trace(self):
        return dict(wait_steps=np.asarray(self.wait_steps, dtype=int),
                    replan_steps=np.asarray([t for t, _, _ in self.attempts], dtype=int),
                    replan_reasons=np.asarray([r for _, r, _ in self.attempts], dtype="U8"),
                    replan_ok=np.asarray([ok for _, _, ok in self.attempts], dtype=bool),
                    **{f"route_{t}": path for t, path in self.routes})


def build(scene, parameters, seed):
    seed = scene.seed if seed is None else seed
    path = rrt_connect(scene, parameters, seed, adaptive=True, guided=True)
    return Online(scene, parameters, path, seed), path
