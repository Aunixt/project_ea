"""RRT-Connect and a differential-drive Pure Pursuit tracker, written locally.

The search is geometric, not kinodynamic: acceleration-limited tracking and a
braking-rollout safety check turn its polyline into executable (v, omega).
"""
from dataclasses import dataclass, asdict
import math

import numpy as np

from .planners import wrap
from .swept_disc import SweptDisc
from .worlds import DT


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
    passage_bias: float = 0.15

    def __post_init__(self):
        positive = (self.step_size, self.max_iterations, self.lookahead,
                    self.cruise_speed, self.linear_acceleration, self.angular_acceleration)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("RRT distances, iteration count, speed and accelerations must be positive")
        if not isinstance(self.max_iterations, int):
            raise ValueError("max_iterations must be an integer")
        if not 0 <= self.goal_bias <= 1 or not 0 <= self.passage_bias <= 1:
            raise ValueError("goal_bias and passage_bias must be in [0,1]")
        if self.cruise_speed > 1:
            raise ValueError("cruise_speed must be in (0,1]")
        if self.linear_acceleration > 1.5 or self.angular_acceleration > 3.0:
            raise ValueError("Accelerations exceed simulator limits (1.5, 3.0)")
        if not np.isfinite(self.path_margin) or not 0 <= self.safety_margin < self.path_margin:
            raise ValueError("Require 0 <= safety_margin < path_margin")

    def dict(self):
        return asdict(self)


class PlanningFailure(ValueError):
    """No path found within the declared search budget (not proof of infeasibility)."""


def _passage_targets(space, reserve):
    """Seed the centerline of gaps too tight to allow the shortcut reserve."""
    targets = []
    for i, a in enumerate(space.boxes):
        for j in range(i):
            b = space.boxes[j]
            for axis in (0, 1):  # travel along x or y
                across = 1-axis
                near, far = max(a[axis], b[axis]), min(a[axis+2], b[axis+2])
                lower = min(a[across+2], b[across+2])
                upper = max(a[across], b[across])
                slack = (upper-lower)/2 - space.radius
                if near >= far or not 0 < slack < reserve:
                    continue
                center = (lower+upper)/2
                for along in (near-space.radius, (near+far)/2, far+space.radius):
                    point = np.array([along, center] if axis == 0 else [center, along])
                    if space.clear(point, point):
                        targets.append(point)
    return targets


class _Tree:
    """Store nodes contiguously so nearest queries never rebuild the tree."""

    def __init__(self, root):
        self.nodes = np.empty((64, 2))
        self.nodes[0] = root
        self.parents = [-1]

    def nearest(self, target):
        dx, dy = (self.nodes[:len(self.parents)] - target).T
        return int(np.argmin(dx*dx + dy*dy))

    def append(self, point, parent):
        index = len(self.parents)
        if index == len(self.nodes):
            larger = np.empty((2*index, 2))
            larger[:index] = self.nodes
            self.nodes = larger
        self.nodes[index] = point
        self.parents.append(parent)
        return index

    def branch(self, index):
        result = []
        while index != -1:
            result.append(self.nodes[index])
            index = self.parents[index]
        return result[::-1]


def _shortcut(route, visible):
    """Skip whole vertices, then trim bends in both traversal directions.

    Only new chords need the extra tracking clearance. Unchanged portions
    of the tree edges are already valid even inside a narrow passage.
    """
    result, cursor = [route[0]], 0
    while cursor < len(route)-1:
        nxt = len(route)-1
        while nxt > cursor+1 and not visible(route[cursor], route[nxt]):
            nxt -= 1
        result.append(route[nxt])
        cursor = nxt

    for _pass in range(2):
        trimmed = [result[0]]
        for b, c in zip(result[1:-1], result[2:]):
            a = trimmed[-1]
            if visible(a, c):
                continue
            # Replace the tip B of A-B-C by a chord between its two sides.
            # Keep only tested chords; visibility need not be monotone.
            lo, hi = 0., 1.
            ab, cb = a-b, c-b
            for _ in range(6):
                fraction = (lo+hi)/2
                if visible(b+fraction*ab, b+fraction*cb):
                    lo = fraction
                else:
                    hi = fraction
            saved = lo*(math.dist(a, b) + math.dist(b, c) - math.dist(a, c))
            if saved > 0.01:  # Avoid extra vertices for sub-centimeter gains.
                trimmed.extend((b+lo*ab, b+lo*cb))
            else:
                trimmed.append(b)
        trimmed.append(result[-1])
        result = trimmed[::-1]
    return np.asarray(result)


def rrt_connect(scene, parameters=None, seed=None):
    """Grow alternating trees from start/goal, greedily connect, then shortcut.

    Fixed RNG seed gives a repeatable path; no A* or DWA is used. Every edge,
    including a shortcut, is checked with the inflated robot geometry.
    """
    p = parameters or RRTParameters()
    rng = np.random.default_rng(scene.seed if seed is None else seed)
    start, goal = np.asarray(scene.start[:2], float), np.asarray(scene.goal[:2], float)
    space = SweptDisc(scene.rectangles, p.path_margin)
    if not space.clear(start, start) or not space.clear(goal, goal):
        raise PlanningFailure("Start/goal violates inflated-map clearance")
    if math.dist(start, goal) < 1e-12:
        return start[None, :]
    if space.clear(start, goal):
        return np.array([start, goal])
    trees = [_Tree(start), _Tree(goal)]
    # Prefer an extra control step of clearance when there is room to turn.
    # Spend at most 10% of the same iteration budget on this preference.
    # Every edge already grown remains valid when the extra margin is lifted.
    reserve = p.cruise_speed*DT
    preferred = SweptDisc(scene.rectangles, p.path_margin+reserve)
    prefer_steps = p.max_iterations // 10
    if not preferred.clear(start, start) or not preferred.clear(goal, goal):
        prefer_steps = 0
    passages = []

    def extend(tree, index, target, visible):
        origin = tree.nodes[index]
        delta = target-origin
        distance = math.hypot(*delta)
        if distance == 0:
            return index, True
        reached = distance <= p.step_size
        point = target if reached else origin+delta*(p.step_size/distance)
        if not reached and point[0] == origin[0] and point[1] == origin[1]:
            return None, False  # Step too small to change the coordinates.
        if not visible(origin, point):
            return None, False
        return tree.append(point, index), reached

    for iteration in range(p.max_iterations):
        if iteration == prefer_steps and p.passage_bias:
            passages = _passage_targets(space, reserve)
        visible = preferred.clear if iteration < prefer_steps else space.clear
        active, other = trees if iteration % 2 == 0 else trees[::-1]
        draw = rng.random()
        if draw < p.goal_bias:
            sample = other.nodes[0]
        elif passages and draw < p.goal_bias + (1-p.goal_bias)*p.passage_bias:
            sample = passages[int(rng.random()*len(passages))]
        else:
            sample = rng.uniform(0, 20, 2)
        index, _ = extend(active, active.nearest(sample), sample, visible)
        if index is None:
            continue
        target = active.nodes[index]
        # Each successful straight step is closer than every previous node.
        # CONNECT therefore only needs one nearest-neighbor query.
        opposite = other.nearest(target)
        while True:
            opposite, reached = extend(other, opposite, target, visible)
            if opposite is None:
                break
            if reached:
                route = active.branch(index) + other.branch(opposite)[-2::-1]
                if active is trees[1]:
                    route.reverse()
                return _shortcut(route, preferred.clear)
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
        # Parameterize by distance along the polyline, independent of how the
        # planner subdivides a straight edge. Repeated vertices have no length.
        lengths = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.path = self.path[np.r_[True, lengths > 0]]
        lengths = lengths[lengths > 0]
        self.arclength = np.r_[0., np.cumsum(lengths)]
        self.direction = np.diff(self.path, axis=0) / lengths[:, None]
        self.progress = 0.
        self.no_safe_steps = 0
        self.clear = SweptDisc(scene.rectangles, parameters.safety_margin).clear
        self.dv = parameters.linear_acceleration*DT
        self.dw = parameters.angular_acceleration*DT

    def _braked_velocity(self, v, w):
        return max(0., v-self.dv), math.copysign(max(0., abs(w)-self.dw), w)

    def _brake(self, action):
        return np.array(self._braked_velocity(*action))

    def _safe(self, state, action):
        # Check each Euler segment through the final translational braking
        # step. Once v is zero, rotation does not alter a disc's footprint.
        x, y, theta = map(float, state)
        v, w = map(float, action)
        while True:
            nx, ny = x+v*DT*math.cos(theta), y+v*DT*math.sin(theta)
            if not self.clear((x, y), (nx, ny)):
                return False
            if v <= self.dv:
                return True
            x, y, theta = nx, ny, theta+w*DT
            v, w = self._braked_velocity(v, w)

    def _point_at(self, distance):
        if distance >= self.arclength[-1]:
            return self.path[-1]
        i = int(np.searchsorted(self.arclength, distance, side="right")) - 1
        return self.path[i] + (distance-self.arclength[i])*self.direction[i]

    def _target(self, position):
        # Project onto nearby forward segments only. A spatially close return
        # branch of a U-shaped path must not advance the tracker across a wall.
        start = self.progress
        end = start + 2*self.p.lookahead
        first = int(np.searchsorted(self.arclength, start, side="right")) - 1
        best = math.inf
        for i in range(first, len(self.direction)):
            base = self.arclength[i]
            if base >= end:
                break
            delta = position-self.path[i]
            along = base + delta @ self.direction[i]
            s = max(start, base, min(along, end, self.arclength[i+1]))
            distance = math.hypot(*(delta - (s-base)*self.direction[i]))
            if distance < best:
                best, self.progress = distance, s

        aim = min(self.arclength[-1], self.progress+self.p.lookahead)
        while aim > self.progress:
            point = self._point_at(aim)
            if self.clear(position, point):
                return point
            aim -= 0.05
        nearest = self._point_at(self.progress)
        return nearest if self.clear(position, nearest) else None

    def decide(self, state, previous):
        p = self.p
        target = self._target(state[:2])
        if target is None:
            self.no_safe_steps += 1
            return self._brake(previous)
        delta = target-state[:2]
        distance = math.hypot(*delta)
        if distance < 1e-12:
            return self._brake(previous)
        alpha = wrap(math.atan2(delta[1], delta[0])-state[2])
        speed = p.cruise_speed*min(1., distance/p.lookahead)*max(0., math.cos(alpha))**3
        if abs(alpha) > 0.6:
            speed = 0.
            omega = 2.*alpha
        else:
            omega = 2.*speed*math.sin(alpha)/max(distance, 0.05)
        v, w = previous
        action = np.array([min(1., v+self.dv, max(0., v-self.dv, speed)),
                           min(1.5, w+self.dw, max(-1.5, w-self.dw, omega))])
        if self._safe(state, action):
            return action
        self.no_safe_steps += 1
        return self._brake(previous)
