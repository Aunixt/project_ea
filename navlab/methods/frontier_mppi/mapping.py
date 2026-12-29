"""Scan-only mapping for a noise-free, static 20 m arena with known poses.

Grid indices are (x, y); transpose for plotting. Rays with no return are
assumed clear to the simulator's effective no-return threshold. No rectangle
coordinates, obstacle identities, map seed or simulated future poses enter here.
"""
import math

import numpy as np
from scipy import ndimage

from ...environment.worlds import RADIUS


UNKNOWN, FREE, HIT = 0, 1, 2


class ScanMap:
    def __init__(self, beams=240, range_m=6., cell=.1):
        self.cell = cell
        self.beams = beams
        self.range_m = range_m
        n = round(20 / cell)
        self.cells = np.zeros((n, n), dtype=np.uint8)
        self.axis = (np.arange(n) + .5) * cell
        self.first_seen = np.full_like(self.cells, -1, dtype=np.int32)
        self.first_hit = self.first_seen.copy()

    def update(self, state, points, tick):
        """Fuse the same 2×N hits passed to MPPI, without recasting rays."""
        origin = state[:2]
        depth = np.full(self.beams, self.range_m - .02)
        scale = self.beams / (2 * np.pi)
        if points is not None:
            dx, dy = points - origin[:, None]
            azimuth = (np.arctan2(dy, dx) - state[2] + np.pi) * scale
            beam = np.rint(azimuth).astype(int) % self.beams
            np.minimum.at(depth, beam, np.hypot(dx, dy))
            # Preserve static hit evidence even when later beams graze a corner.
            idx = tuple(np.clip(np.floor(points / self.cell).astype(int),
                                0, len(self.axis) - 1))
            self.cells[idx] = HIT
            self.first_hit[idx] = np.where(self.first_hit[idx] < 0, tick, self.first_hit[idx])
            self.first_seen[idx] = np.where(self.first_seen[idx] < 0, tick, self.first_seen[idx])

        # Fill the observed fan by inverse projection. At range discontinuities
        # use the shorter adjacent ray, never interpolate through an occluder.
        spans = [slice(*np.searchsorted(self.axis, [v-self.range_m, v+self.range_m],
                                        side="left")) for v in origin]
        region = tuple(spans)
        local = self.cells[region]
        i, j = np.nonzero(local == UNKNOWN)
        dx = self.axis[spans[0]][i] - origin[0]
        dy = self.axis[spans[1]][j] - origin[1]
        a = (np.arctan2(dy, dx) - state[2] + np.pi) * scale
        k = np.floor(a).astype(int) % self.beams
        free = np.hypot(dx, dy) < np.minimum(depth[k], depth[(k+1) % self.beams])
        local[i[free], j[free]] = FREE
        seen = self.first_seen[region]
        seen[(seen < 0) & (local != UNKNOWN)] = tick

    def distances(self):
        # The arena bounds are known. All unobserved cells block tree edges.
        free = np.pad(self.cells == FREE, 1, constant_values=False)
        return ndimage.distance_transform_edt(free)[1:-1, 1:-1] * self.cell

    def at(self, tick):
        """Restore the evidence available when a particular route was issued."""
        grid = np.zeros_like(self.cells)
        grid[(self.first_seen >= 0) & (self.first_seen <= tick)] = FREE
        grid[(self.first_hit >= 0) & (self.first_hit <= tick)] = HIT
        return grid


class GridSpace:
    """Collision test for RRT over a conservative center-distance field."""

    def __init__(self, distances, cell, margin=0.):
        self.cell = cell
        self.step = .5 * cell
        # Cover both cell half-diagonals (sample and blocked cell) and the
        # worst distance from the line to its nearest check sample.
        self.threshold = RADIUS + margin + math.sqrt(2) * cell + self.step / 2
        self.allowed = distances > self.threshold
        self.n = len(self.allowed)

    def contains(self, point):
        i, j = math.floor(point[0]/self.cell), math.floor(point[1]/self.cell)
        return 0 <= i < self.n and 0 <= j < self.n and self.allowed[i, j]

    def clear(self, start, end):
        if not self.contains(start) or not self.contains(end):
            return False
        count = math.ceil(math.dist(start, end) / self.step)
        if count <= 1:
            return True
        f = np.arange(1, count) / count
        x = ((start[0] + f * (end[0]-start[0])) / self.cell).astype(int)
        y = ((start[1] + f * (end[1]-start[1])) / self.cell).astype(int)
        return bool(self.allowed[x, y].all())
