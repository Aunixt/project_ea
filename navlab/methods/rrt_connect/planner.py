"""Bidirectional tree search and path shortcutting on the static map."""
import math

import numpy as np

from ...environment.swept_disc import SweptDisc
from ...environment.worlds import DT
from .. import PlanningFailure
from .parameters import RRTParameters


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
