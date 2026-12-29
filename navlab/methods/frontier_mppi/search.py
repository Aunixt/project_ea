"""Reachable frontier viewpoints and a scan-map RRT-Connect query."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from .. import PlanningFailure
from ..rrt_connect.planner import connect_in_space, SearchStats
from ..rrt_connect.parameters import RRTParameters
from .mapping import FREE, HIT, UNKNOWN, GridSpace


@dataclass
class Route:
    points: np.ndarray
    terminal: bool
    frontier: np.ndarray | None
    candidates: int


def travel_field(mask, start, cell, penalty=None):
    """Distance estimates for ranking only; no grid path is used as a guide."""
    # Compact the graph to free cells. A diagonal cannot cut a blocked corner.
    indices = np.full(mask.shape, -1, dtype=np.int32)
    n = np.count_nonzero(mask)
    indices[mask] = np.arange(n)
    x, y = np.nonzero(mask)
    edges = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        i, j = x + dx, y + dy
        valid = (i < len(mask)) & (j >= 0) & (j < len(mask))
        a, b = x[valid], y[valid]
        ok = mask[a+dx, b+dy] & mask[a+dx, b] & mask[a, b+dy]
        length = np.full(np.count_nonzero(ok), cell*math.hypot(dx, dy))
        if penalty is not None:
            u, v = a[ok], b[ok]
            length *= 1 + .5 * (penalty[u,v] + penalty[u+dx,v+dy])
        edges.append((indices[a[ok], b[ok]], indices[a[ok]+dx, b[ok]+dy], length))
    src, dst, length = map(np.concatenate, zip(*edges))
    graph = sparse.csr_matrix((length, (src, dst)), shape=(n, n))
    field = np.full(mask.shape, np.inf)
    field[mask] = dijkstra(graph, directed=False, indices=int(indices[start]))
    return field


def detour_cost(obstacles, cell, goal, xy):
    """Optimistic extra distance caused by *observed* walls, for ranking only.

    A coarse cell is potentially traversable if it has any plausible center.
    Unknown cells can contribute to this heuristic, never to the motion mask.
    Subtract the unobstructed octile distance to avoid a grid-direction bias.
    """
    stride = round(.2 / cell)
    n = len(obstacles) // stride
    coarse = (obstacles > .32).reshape(n, stride, n, stride).any(axis=(1, 3))
    scale = stride * cell
    end = np.floor(goal / scale).astype(int)
    if not coarse[tuple(end)]:
        return np.zeros(len(xy))
    potential = travel_field(coarse, tuple(end), scale)
    idx = np.floor(xy / scale).astype(int)
    costs = potential[tuple(idx.T)]
    diff = np.abs(idx - end)
    direct = scale * (diff.max(axis=1) + (math.sqrt(2)-1) * diff.min(axis=1))
    return np.where(np.isfinite(costs), np.maximum(0., costs - direct - 1.e-8), 0.)


def viewpoints(grid, distances, travel, goal, avoid, obstacles, start, wide, lookahead=False,
               heading=None):
    """Rank stand-off positions just inside the reachable side of a frontier."""
    cell = grid.cell
    unknown = grid.cells == UNKNOWN
    edge = (grid.cells == FREE) & ndimage.binary_dilation(unknown)
    # Do not chase tiny shadows on the far side of an observed obstacle.
    edge &= obstacles > .35
    fi, fj = np.nonzero(edge)
    if not len(fi):
        return []
    interior = np.isfinite(travel) & (distances > (.62 if wide else .55))
    if not np.any(interior):
        return []
    nearest = ndimage.distance_transform_edt(~interior, return_distances=False, return_indices=True)
    i, j = nearest[:, fi, fj]
    xy = (np.column_stack((i, j)) + .5) * cell
    fronts = (np.column_stack((fi, fj)) + .5) * cell
    cost = travel[i, j]
    # Fraction of unknown cells in a 3 m window is an information-gain proxy.
    gain = ndimage.uniform_filter(unknown.astype(float), size=2*round(1.5/cell)+1,
                                  mode="constant")[fi, fj]
    keep = (np.linalg.norm(fronts-xy, axis=1) < .95) & (cost > .7) & (gain > .06)
    score = np.linalg.norm(goal-xy, axis=1) + .68 * cost - .75 * gain
    if wide:
        # Favor a roomy approach and an exit rather than the tip of a shadow.
        # Unknown space counts as blocked for motion, not as a physical wall.
        offset = np.linalg.norm(xy-start, axis=1)
        score += 2.5 * np.maximum(0., 1.-obstacles[i, j])
        score += 1.8 * np.maximum(0., .9-obstacles[fi, fj])
        score += 2. * np.maximum(0., min(2.6, grid.range_m*.55)-offset)
    if lookahead:
        score += detour_cost(obstacles, cell, goal, xy)
    if heading is not None:
        # Soft preference only. A U-turn is still possible in a cul-de-sac.
        delta = xy - start
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        score += .65 * (1. - np.cos(bearing - heading))
    for point in avoid:
        score += 5 * np.maximum(0., 1.-np.linalg.norm(xy-point, axis=1)/2.)
    # Cluster nearby targets by retaining only the best in each 0.85 m patch.
    ranked = []
    for k in np.argsort(np.where(keep, score, np.inf)):
        if not keep[k] or len(ranked) >= 8:
            break
        if all(math.dist(xy[k], p) >= .85 for p, _ in ranked):
            ranked.append((xy[k], fronts[k]))
    return ranked


class FrontierSearch:
    def __init__(self, goal, seed, max_iterations, policy):
        self.goal = np.asarray(goal, float)
        self.rng = np.random.default_rng(seed)
        self.params = RRTParameters(max_iterations=max_iterations, passage_bias=0.)
        self.wide = policy != "basic"
        self.lookahead = policy == "lookahead"
        self.steady = policy == "steady"
        self.queries = self.iterations = self.failures = 0

    def connect(self, start, end, space, preferred, stats, sample):
        """Search hook shared by the RRT and A* frontier planners."""
        return connect_in_space(start, end, self.params, self.rng, space,
                                preferred, stats=stats, sample_free=sample,
                                validate_shortcut=True)

    def plan(self, grid, start, avoid=(), heading=None):
        cell = grid.cell
        distances = grid.distances()
        hard = GridSpace(distances, cell)
        if not hard.contains(start):
            return None
        si = tuple(np.floor(start / cell).astype(int))
        # Match the original 0.22 m margin when possible, relax in tight areas.
        margin = min(.22, distances[si] - hard.threshold - 1.e-6)
        regular = GridSpace(distances, cell, margin)
        wide = GridSpace(distances, cell, margin + .08)
        obstacles = ndimage.distance_transform_edt(
            np.pad(grid.cells != HIT, 1, constant_values=False))[1:-1, 1:-1] * cell
        penalty = 4. * np.maximum(0., .85-obstacles)**2 if self.wide else None
        travel = travel_field(hard.allowed, si, cell, penalty)
        reachable = np.isfinite(travel)
        samples = (np.argwhere(reachable) + .5) * cell

        def sample(rng):
            return samples[rng.integers(len(samples))]

        targets = []
        if hard.contains(self.goal) and reachable[tuple((self.goal / cell).astype(int))]:
            targets.append((self.goal, None))
        targets.extend(viewpoints(grid, distances, travel, self.goal, avoid, obstacles,
                                  start, self.wide, self.lookahead and not targets,
                                  heading if self.steady else None))
        for end, frontier in targets[:3]:
            for space, preferred in ((regular, wide), (hard, regular)):
                if not space.contains(end):
                    continue
                self.queries += 1
                stats = SearchStats()
                try:
                    path = self.connect(start, end, space, preferred, stats, sample)
                except PlanningFailure:
                    self.failures += 1
                else:
                    # A shortcut can leave an immediate backwards kink when
                    # the stricter smoothing reserve fails at the current pose.
                    if self.wide and len(path) > 2:
                        while len(path) > 2 and space.clear(path[0], path[2]):
                            path = np.delete(path, 1, axis=0)
                    return Route(path, frontier is None, frontier, len(targets))
                finally:
                    self.iterations += stats.iterations
        return None
