"""Point-cloud substitutions for geometric queries in the course DWA."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from ...environment.worlds import RADIUS
from .._point_cloud import route_poses
from ..dwa.planner import DWA, Parameters as DWAParameters


class ScanDWA(DWA):
    """Retain the course velocity grid, rollouts, braking bound, and scores."""

    def __init__(self, goal, parameters=None):
        options = parameters or DWAParameters()
        # A guided controller acquires its first route after the first scan.
        initial = np.asarray([goal]) if options.path_weight else None
        super().__init__(SimpleNamespace(goal=goal), options, initial)
        self.index = 0
        self.tree = None
        self.counts = []

    def prepare_backend(self):
        pass

    def set_path(self, path):
        self.poses = route_poses(path, spacing=.08)
        self.path = self.poses[:, :2]
        self.arc_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]
        self.index = self.progress = 0

    def obstacle_clearance(self, points):
        """Exact nearest return minus robot radius, also respecting the arena."""
        x, y = points[..., 0], points[..., 1]
        distance = np.minimum(np.minimum(x, 20.-x), np.minimum(y, 20.-y))
        if self.tree is not None:
            distance = np.minimum(distance, self.tree.query(points, k=1)[0])
        return distance - RADIUS

    def waypoint_visible(self, position, point):
        n = max(2, int(np.linalg.norm(point-position)/.05)+2)
        return bool(np.all(self.obstacle_clearance(np.linspace(position, point, n)) > .12))

    def target(self, state):
        if self.path is None:
            return super().target(state)
        # Same nearest-progress / last-visible rule as course DWA. Check the
        # most likely winners first to avoid a scan query per 8 cm path sample.
        remaining = self.path[self.progress:]
        distances = np.linalg.norm(remaining-state[:2], axis=1)
        far = np.flatnonzero(distances[1:] > self.p.lookahead)
        stop = int(far[0]+1) if len(far) else len(remaining)
        aim = 0
        for k in range(stop-1, 0, -1):
            if self.waypoint_visible(state[:2], remaining[k]):
                aim = k
                break
        for k in np.argsort(distances[:aim+1], kind="stable"):
            if k == 0 or self.waypoint_visible(state[:2], remaining[k]):
                self.progress += int(k)
                break
        return remaining[aim]

    def command_from_points(self, state, previous, points):
        self.tree = cKDTree(points.T) if points is not None and points.size else None
        action = self.decide(state, previous)
        self.index = self.progress
        self.counts.append(self.candidate_counts)
        return action
