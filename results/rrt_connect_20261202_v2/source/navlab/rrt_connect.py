"""RRT-Connect and a differential-drive Pure Pursuit tracker, written locally.

The search is geometric, not kinodynamic: acceleration-limited tracking and a
braking-rollout safety check turn its polyline into executable (v, omega).
"""
from dataclasses import dataclass, asdict

import numpy as np

from .planners import wrap
from .worlds import DT, clearance, line_clear


@dataclass(frozen=True)
class RRTParameters:
    step_size: float = 0.7
    max_iterations: int = 5000
    goal_bias: float = 0.1
    path_margin: float = 0.22
    lookahead: float = 0.5
    cruise_speed: float = 0.8
    linear_acceleration: float = 1.5
    angular_acceleration: float = 3.0
    safety_margin: float = 0.04

    def __post_init__(self):
        positive = (self.step_size, self.max_iterations, self.lookahead,
                    self.cruise_speed, self.linear_acceleration, self.angular_acceleration)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("RRT distances, iteration count, speed and accelerations must be positive")
        if not isinstance(self.max_iterations, int):
            raise ValueError("max_iterations must be an integer")
        if not 0 <= self.goal_bias <= 1 or not 0 < self.cruise_speed <= 1:
            raise ValueError("goal_bias must be in [0,1] and cruise_speed in (0,1]")
        if self.linear_acceleration > 1.5 or self.angular_acceleration > 3.0:
            raise ValueError("Accelerations exceed simulator limits (1.5, 3.0)")
        if not 0 <= self.safety_margin < self.path_margin:
            raise ValueError("Require 0 <= safety_margin < path_margin")

    def dict(self):
        return asdict(self)


class PlanningFailure(ValueError):
    """No path found within the declared search budget (not proof of infeasibility)."""


def rrt_connect(scene, parameters=None, seed=None):
    """Grow alternating trees from start/goal, greedily connect, then shortcut.

    Fixed RNG seed gives a repeatable path; no A* or DWA is used. Every edge,
    including a shortcut, is checked with the inflated robot geometry. The
    0.025 m extra margin covers the maximum 0.05 m collision sampling interval.
    """
    p = parameters or RRTParameters()
    rng = np.random.default_rng(scene.seed if seed is None else seed)
    start, goal = np.asarray(scene.start[:2], float), np.asarray(scene.goal[:2], float)
    margin = p.path_margin+0.025
    if np.any(clearance(np.array([start, goal]), scene.rectangles) <= margin):
        raise PlanningFailure("Start/goal violates inflated-map clearance")
    if np.linalg.norm(start-goal) < 1e-12:
        return start[None, :]

    def visible(a, b):
        return line_clear(a, b, scene.rectangles, margin)

    if visible(start, goal):
        return np.array([start, goal])
    trees = [[start.copy()], [goal.copy()]]
    parents = [[-1], [-1]]

    def extend(tree, target):
        nodes = np.asarray(trees[tree])
        index = int(np.argmin(np.linalg.norm(nodes-target, axis=1)))
        delta = target-nodes[index]
        distance = np.linalg.norm(delta)
        if distance < 1e-12:
            return index, True
        point = nodes[index]+delta*min(1., p.step_size/distance)
        if not visible(nodes[index], point):
            return None, False
        trees[tree].append(point)
        parents[tree].append(index)
        return len(trees[tree])-1, distance <= p.step_size

    def branch(tree, index):
        result = []
        while index != -1:
            result.append(trees[tree][index])
            index = parents[tree][index]
        return result[::-1]

    for iteration in range(p.max_iterations):
        active = iteration % 2
        other = 1-active
        sample = trees[other][0] if rng.random() < p.goal_bias else rng.uniform(0, 20, 2)
        index, _ = extend(active, sample)
        if index is None:
            continue
        target = trees[active][index]
        # At most a world diagonal / step size greedy extensions.
        while True:
            opposite, reached = extend(other, target)
            if opposite is None:
                break
            if reached:
                branches = {active: branch(active, index), other: branch(other, opposite)}
                route = branches[0]+branches[1][-2::-1]
                # Deterministic farthest-visible shortcutting, without changing
                # homotopy through obstacles or claiming an optimal path.
                result, cursor = [route[0]], 0
                while cursor < len(route)-1:
                    nxt = len(route)-1
                    while nxt > cursor+1 and not visible(route[cursor], route[nxt]):
                        nxt -= 1
                    result.append(route[nxt])
                    cursor = nxt
                return np.asarray(result)
    raise PlanningFailure(f"RRT-Connect exhausted {p.max_iterations} iterations")


class PurePursuit:
    """Polyline Pure Pursuit with turn-in-place and checked braking fallback.

    kappa=2*sin(alpha)/distance, omega=v*kappa. Sharp heading errors are
    handled by stopping and turning, which is valid for this circular diff robot.
    The final orientation is unconstrained, matching the existing success rule.
    """
    def __init__(self, scene, parameters, path):
        self.scene, self.p = scene, parameters
        self.path = np.asarray(path, float)
        if (self.path.ndim != 2 or self.path.shape[1] != 2 or not len(self.path)
                or not np.isfinite(self.path).all()):
            raise ValueError("Expected nonempty N x 2 path")
        # Interpolate the entire polyline: aiming at a distant corner alone can
        # create a wide arc which leaves even a collision-free path's corridor.
        segments = [np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b-a)/0.05)))+1)[:-1]
                    for a, b in zip(self.path[:-1], self.path[1:])]
        self.samples = np.vstack([*segments, self.path[-1:]])
        self.arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.samples, axis=0), axis=1))]
        self.progress = 0
        self.no_safe_steps = 0

    def _brake(self, action):
        delta = np.array([self.p.linear_acceleration, self.p.angular_acceleration])*DT
        return np.sign(action)*np.maximum(np.abs(action)-delta, 0)

    def _safe(self, state, action):
        # Execute the proposed step, then brake both axes to zero. All swept
        # straight Euler segments are checked, with Lipschitz sampling padding.
        pose, command = np.array(state, float), np.array(action, float)
        points = [pose[:2].copy()]
        while True:
            nxt = pose[:2]+command[0]*DT*np.array([np.cos(pose[2]), np.sin(pose[2])])
            n = max(1, int(np.ceil(np.linalg.norm(nxt-pose[:2])/0.025)))
            points.extend(np.linspace(pose[:2], nxt, n+1)[1:])
            pose[:2] = nxt
            pose[2] += command[1]*DT
            command = self._brake(command)
            if np.max(np.abs(command)) < 1e-12:
                break
        return bool(np.min(clearance(np.asarray(points), self.scene.rectangles)) >
                    self.p.safety_margin+0.0125)

    def decide(self, state, previous):
        p = self.p
        # Nearest point only in a local forward window prevents jumps between
        # spatially close branches of a U-shaped path.
        end = int(np.searchsorted(self.arclength, self.arclength[self.progress]+2*p.lookahead))
        end = min(len(self.samples), max(self.progress+1, end))
        self.progress += int(np.argmin(np.linalg.norm(self.samples[self.progress:end]-state[:2], axis=1)))
        target_index = min(len(self.samples)-1, int(np.searchsorted(
            self.arclength, self.arclength[self.progress]+p.lookahead)))
        # Do not cut across an obstacle at a polyline corner.
        while target_index > self.progress and not line_clear(
                state[:2], self.samples[target_index], self.scene.rectangles, p.safety_margin+0.025):
            target_index -= 1
        delta = self.samples[target_index]-state[:2]
        distance = float(np.linalg.norm(delta))
        alpha = wrap(np.arctan2(delta[1], delta[0])-state[2])
        speed = min(p.cruise_speed, 1.5*distance)*max(0., np.cos(alpha))**3
        if abs(alpha) > 0.6:
            speed = 0.
            omega = 2.*alpha
        else:
            omega = 2.*speed*np.sin(alpha)/max(distance, 0.05)
        limit = np.array([p.linear_acceleration, p.angular_acceleration])*DT
        lower = np.maximum([0., -1.5], previous-limit)
        upper = np.minimum([1., 1.5], previous+limit)
        action = np.clip([speed, omega], lower, upper)
        if self._safe(state, action):
            return action
        self.no_safe_steps += 1
        return self._brake(previous)
