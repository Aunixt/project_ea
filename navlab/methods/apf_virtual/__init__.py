"""Select temporary attractive targets only on stagnation, preserving APF forces."""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import dist

import numpy as np
import shapely

from ..apf.planner import velocity
from ..apf.recovery import RecoveringAPF, RecoveryParameters
from ...environment.worlds import RADIUS


@dataclass(frozen=True)
class Parameters(RecoveryParameters):
    corner_gap: float = 0.95
    edge_gap: float = 0.55
    reach: float = 0.40
    target_timeout: int = 220


def shortest_detour(points, graph):
    """Dijkstra on a small visibility graph. Vertices 0 and 1 are start and goal."""
    queue = [(0., 0)]
    best = {0: 0.}
    parent = {}
    while queue:
        cost, i = heappop(queue)
        if cost > best[i]:
            continue
        if i == 1:
            route = []
            while parent[i] != 0:
                i = parent[i]
                route.append(points[i])
            return route[::-1]
        for j in graph[i]:
            value = cost + dist(points[i], points[j])
            if value < best.get(j, float("inf")):
                best[j] = value
                parent[j] = i
                heappush(queue, (value, j))
    return []


class VirtualAPF(RecoveringAPF):
    def __init__(self, scene, parameters):
        super().__init__(scene, parameters)
        self.tree = None
        self.route = []
        self.failed_target = None

    def detour(self, q, gap, margin):
        """Try offset corners with collision-free chords, relaxing only the search margin."""
        pad = RADIUS + self.p.corner_gap
        candidates = {(x, y) for x0, y0, x1, y1 in self.bounds
                      for x in (x0-pad, x1+pad) for y in (y0-pad, y1+pad)
                      if min(x, y, 20-x, 20-y) > RADIUS+margin
                      and dist(q, (x, y)) > self.p.reach
                      and (x, y) != self.failed_target}
        points = [q, self.goal, *sorted(candidates)]
        if len(points) == 2:
            return []
        # Exclude the direct edge: the unmodified controller just stalled on it.
        i, j = np.triu_indices(len(points), 1)
        i, j = i[1:], j[1:]
        chords = shapely.linestrings(np.asarray(points)[np.column_stack([i, j])])
        radius = RADIUS + np.where(i == 0, min(margin, 0.9*gap), margin)
        hits, _ = self.tree.query(chords, predicate="dwithin", distance=radius)
        keep = np.ones(len(i), dtype=bool)
        keep[hits] = False
        graph = [[] for _ in points]
        for a, b in zip(i[keep].tolist(), j[keep].tolist()):
            graph[a].append(b)
            graph[b].append(a)
        return shortest_detour(points, graph)

    def start(self, q, heading, gap):
        if self.tree is None:
            self.tree = shapely.STRtree([shapely.box(*b) for b in self.bounds])
        self.route = self.detour(q, gap, self.p.edge_gap) or self.detour(q, gap, 0.12)
        if not self.route:
            self.resume()
            return
        self.mode = "virtual"
        self.target = self.route.pop(0)
        self.age = 0

    def recover(self, q, heading, previous, rep):
        if dist(q, self.target) < self.p.reach:
            if not self.route:
                self.resume()
                return None
            self.target = self.route.pop(0)
            self.age = 0
        if self.age >= self.p.target_timeout:
            self.failed_target = self.target
            self.resume()
            return None
        self.age += 1
        force = self.force(q, self.target, rep)
        return velocity(force, heading, previous, self.p)


def build(scene, parameters, seed):
    # The graph is built after a stall, never as a precomputed global input.
    return VirtualAPF(scene, parameters), None


def trace_tag(parameters, seed):
    return f"k{parameters.k_rep:g}_gap{parameters.corner_gap:g}_s{seed}"
