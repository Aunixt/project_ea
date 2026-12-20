"""Simulate local range returns for the point-cloud planners."""
import numpy as np


class StaticLidar:
    def __init__(self, rectangles, beams, range_m):
        angles = np.linspace(-np.pi, np.pi, beams, endpoint=False)
        self.directions = np.column_stack([np.cos(angles), np.sin(angles)])
        self.range_m = range_m
        boxes = np.asarray(rectangles, dtype=float).reshape(-1, 4)
        self.minimum = boxes[:, :2] - boxes[:, 2:] / 2
        self.maximum = boxes[:, :2] + boxes[:, 2:] / 2

    def points(self, state):
        origin, heading = state[:2], state[2]
        cos, sin = np.cos(heading), np.sin(heading)
        rays = self.directions @ np.array([[cos, sin], [-sin, cos]])
        parallel = np.abs(rays) < 1e-12
        divisor = np.where(parallel, 1.0, rays)
        wall = (np.where(rays > 0, 20.0, 0.0) - origin) / divisor
        distance = np.min(np.where(parallel, np.inf, wall), axis=1)

        if len(self.minimum):
            low = (self.minimum - origin) / divisor[:, None, :]
            high = (self.maximum - origin) / divisor[:, None, :]
            parallel_axis = parallel[:, None, :]
            outside = (origin < self.minimum) | (origin > self.maximum)
            near = np.max(np.where(parallel_axis, -np.inf, np.minimum(low, high)), axis=2)
            far = np.min(np.where(parallel_axis, np.inf, np.maximum(low, high)), axis=2)
            intersects = (far >= np.maximum(near, 0)) & ~np.any(parallel_axis & outside, axis=2)
            entry = np.where(near >= 0, near, far)
            distance = np.minimum(distance, np.min(np.where(intersects, entry, np.inf), axis=1))

        hits = (distance > 0) & (distance < self.range_m - 0.02)
        if not hits.any():
            return None
        return (origin + distance[hits, None] * rays[hits]).T
