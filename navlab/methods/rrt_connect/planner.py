"""Bidirectional tree search and path shortcutting on the static map."""
from dataclasses import dataclass
import math

import numpy as np

from ...environment.swept_disc import SweptDisc
from ...environment.worlds import DT
from .. import PlanningFailure
from .guidance import PassageGuide
from .parameters import RRTParameters


@dataclass
class SearchStats:
    iterations: int = 0
    nodes: int = 0
    edge_checks: int = 0
    passage_draws: int = 0
    traversals: int = 0


def _passage_targets(space, reserve, *, grouped=False):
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
                points = []
                for along in (near-space.radius, (near+far)/2, far+space.radius):
                    point = np.array([along, center] if axis == 0 else [center, along])
                    if space.clear(point, point):
                        points.append(point)
                if not grouped:
                    targets.extend(points)
                elif len(points) == 3 and space.clear(points[0], points[2]):
                    targets.append((points[0], points[2]))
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


def rrt_connect(scene, parameters=None, seed=None, *, adaptive=False, feedback=True, guided=False, stats=None):
    """Grow alternating trees from start/goal, greedily connect, then shortcut.

    Fixed RNG seed gives a repeatable path; no A* or DWA is used. Every edge,
    including a shortcut, is checked with the inflated robot geometry.
    """
    if guided and not adaptive:
        raise ValueError("Guided approaches require paired passage sampling")
    p = parameters or RRTParameters()
    rng = np.random.default_rng(scene.seed if seed is None else seed)
    start, goal = np.asarray(scene.start[:2], float), np.asarray(scene.goal[:2], float)
    space = SweptDisc(scene.rectangles, p.path_margin)
    preferred = SweptDisc(scene.rectangles, p.path_margin+p.cruise_speed*DT)
    return connect_in_space(start, goal, p, rng, space, preferred, adaptive=adaptive,
                            feedback=feedback, guided=guided, stats=stats)


def connect_in_space(start, goal, p, rng, space, preferred, *, adaptive=False,
                     feedback=True, guided=False, stats=None, sample_free=None,
                     validate_shortcut=False):
    """Shared tree expansion and shortcutting with caller-supplied edge checks.

    Map-based passage detection requires rectangle geometry. Grid callers set
    passage_bias to zero and provide a sampler over observed traversable cells.
    """
    if not space.clear(start, start) or not space.clear(goal, goal):
        raise PlanningFailure("Start/goal violates inflated-map clearance")
    if math.dist(start, goal) < 1e-12:
        return start[None, :]
    if space.clear(start, goal):
        return np.array([start, goal])
    trees = [_Tree(start), _Tree(goal)]
    if stats is not None:
        stats.nodes = 2
    blocked = [0, 0]
    # Prefer an extra control step of clearance when there is room to turn.
    # Spend at most 10% of the same iteration budget on this preference.
    # Every edge already grown remains valid when the extra margin is lifted.
    reserve = p.cruise_speed*DT
    prefer_steps = p.max_iterations // 10
    if not preferred.clear(start, start) or not preferred.clear(goal, goal):
        prefer_steps = 0
    passages = []
    guide = None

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
        if stats is not None:
            stats.edge_checks += 1
        if not visible(origin, point):
            return None, False
        if stats is not None:
            stats.nodes += 1
        return tree.append(point, index), reached

    for iteration in range(p.max_iterations):
        if stats is not None:
            stats.iterations = iteration+1
        if iteration == prefer_steps and p.passage_bias:
            passages = _passage_targets(space, max(reserve, 0.2) if adaptive else reserve,
                                        grouped=adaptive)
            if guided and passages:
                guide = PassageGuide(passages, space, .5*p.lookahead, stats)
        visible = preferred.clear if iteration < prefer_steps else space.clear
        active, other = trees if iteration % 2 == 0 else trees[::-1]
        side = iteration % 2
        # Increase guidance after failed advances, retaining uniform exploration.
        bias = p.passage_bias
        if adaptive and feedback:
            bias = min(0.65, bias + 0.08*blocked[side])
        exit_point = approach = None
        draw = rng.random()
        if draw < p.goal_bias:
            sample = other.nodes[0]
        elif passages and draw < p.goal_bias + (1-p.goal_bias)*bias:
            if stats is not None:
                stats.passage_draws += 1
            if guide is not None:
                approach = guide.draw(active, side, rng)
                if approach is None:
                    sample = rng.uniform(0, 20, 2)
                else:
                    parent, sample, exit_point, gate = approach
            elif adaptive:
                a, b = passages[int(rng.random()*len(passages))]
                da = math.dist(active.nodes[active.nearest(a)], a)
                db = math.dist(active.nodes[active.nearest(b)], b)
                sample, exit_point = (a, b) if da <= db else (b, a)
            else:
                sample = passages[int(rng.random()*len(passages))]
        else:
            sample = rng.uniform(0, 20, 2) if sample_free is None else sample_free(rng)
        index = active.nearest(sample) if approach is None else parent
        # A prechecked approach can use CONNECT instead of waiting for
        # repeated random draws. Each step is still bounded and checked.
        while True:
            index, reached = extend(active, index, sample, visible)
            if index is None or reached or approach is None:
                break
        if index is None:
            blocked[side] += 1
            continue
        blocked[side] = 0
        # Cross on the checked centerline in bounded steps, avoiding duplicate nodes.
        if reached and exit_point is not None:
            near_exit = active.nearest(exit_point)
            if math.dist(active.nodes[near_exit], exit_point) < 1e-10:
                index = near_exit
            else:
                while True:
                    nxt, done = extend(active, index, exit_point, visible)
                    if nxt is None:
                        break
                    index = nxt
                    if done:
                        if stats is not None:
                            stats.traversals += 1
                        break
            if approach is not None and math.dist(active.nodes[index], exit_point) < 1e-10:
                guide.crossed(side, gate, index)
        target = active.nodes[index]
        # Each successful straight step is closer than every previous node.
        # CONNECT therefore only needs one nearest-neighbor query.
        opposite = (other.nearest(target) if approach is None
                    else guide.connector(other, 1-side, target))
        while True:
            opposite, reached = extend(other, opposite, target, visible)
            if opposite is None:
                break
            if reached:
                route = active.branch(index) + other.branch(opposite)[-2::-1]
                if active is trees[1]:
                    route.reverse()
                trimmed = _shortcut(route, preferred.clear)
                if validate_shortcut:
                    # A shorter subsegment changes the sample locations on an
                    # otherwise unchanged grid edge. Recheck the whole polyline,
                    # including residual sides, in its execution direction.
                    for candidate in (trimmed, np.asarray(route)):
                        if all(space.clear(a, b) for a, b in zip(candidate, candidate[1:])):
                            return candidate
                    raise PlanningFailure("Postprocessed route violates the grid mask")
                return trimmed
    raise PlanningFailure(f"RRT-Connect exhausted {p.max_iterations} iterations")
