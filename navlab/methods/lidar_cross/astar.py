"""Eight-neighbor A* over the same observed center mask as RRT-Connect."""
from heapq import heappop, heappush
from math import floor, sqrt

import numpy as np
from scipy import ndimage

from .. import PlanningFailure
from ..frontier_mppi.search import FrontierSearch
from ..rrt_connect.planner import _shortcut

MOVES = [(i, j, sqrt(2.) if i*j else 1.) for i in (-1, 0, 1)
         for j in (-1, 0, 1) if i or j]


class AStarSearch(FrontierSearch):
    """Only change the point-to-point solver. Frontier ranking stays shared."""

    def connect(self, start, end, space, preferred, stats, sample):
        if space.clear(start, end):
            return np.array([start, end])
        allowed, cell = space.allowed, space.cell
        source = tuple(floor(v/cell) for v in start)
        target = tuple(floor(v/cell) for v in end)
        # The four-connected components are unchanged by permitted diagonals.
        # Avoid exhausting a whole room before relaxing the optional margin.
        labels, _ = ndimage.label(allowed)
        if labels[source] == 0 or labels[source] != labels[target]:
            raise PlanningFailure("Disconnected observed components")

        def estimate(node):
            dx, dy = abs(node[0]-target[0]), abs(node[1]-target[1])
            return max(dx, dy) + (sqrt(2.)-1.)*min(dx, dy)

        queue = [(estimate(source), 0., source)]
        costs, parent = {source: 0.}, {}
        while queue:
            _, negative, node = heappop(queue)
            g = -negative
            if g > costs[node]+1.e-9:
                continue
            stats.iterations += 1
            if node == target:
                break
            x, y = node
            for dx, dy, step in MOVES:
                i, j = x+dx, y+dy
                if not (0 <= i < space.n and 0 <= j < space.n and allowed[i, j]):
                    continue
                if dx and dy and not (allowed[x, j] and allowed[i, y]):
                    continue
                nxt = (i, j)
                ng = g+step
                if ng < costs.get(nxt, np.inf)-1.e-9:
                    parent[nxt], costs[nxt] = node, ng
                    heappush(queue, (ng+estimate(nxt), -ng, nxt))
        else:
            raise PlanningFailure("No A* route on the current grid")

        path = [target]
        while path[-1] != source:
            path.append(parent[path[-1]])
        points = (np.asarray(path[::-1], dtype=float)+.5)*cell
        # Preserve the two cell centers when the true endpoints are off-center.
        if len(points) > 2:
            turns = np.any(np.abs(np.diff(points, n=2, axis=0)) > 1.e-7, axis=1)
            points = points[np.r_[True, turns, True]]
        route = np.vstack((start, points, end))
        route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1.e-9]]
        result = _shortcut(route, preferred.clear)
        if not all(space.clear(a, b) for a, b in zip(result, result[1:])):
            raise PlanningFailure("A* shortcut failed the common edge check")
        return result
