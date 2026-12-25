"""Static APF variants using only measured surfaces and optional online guides."""
import math
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Point, LineString, GeometryCollection

from ...environment.worlds import RADIUS, wrap
from .._point_cloud import route_poses
from ..apf.planner import APF, velocity
from ..apf.parameters import Parameters as Basic
from ..apf.recovery import Stagnation
from ..apf_escape import WallAPF, Parameters as Wall
from ..apf_virtual import Parameters as Virtual


def force_parameters(name, profile="base"):
    if name == "apf" and profile == "slow":
        return Basic(k_rep=.30)
    return {"wall": Wall, "virtual": Virtual, "apf": Basic}[name]()


def surfaces(points, position, beams):
    """Split successive returns at discontinuities, including the scan seam."""
    if points is None or not points.size:
        return []
    xy = points.T
    dx, dy = (xy-position).T
    bearings = np.arctan2(dy, dx)
    jumps = (bearings-np.roll(bearings, 1)) % (2*np.pi)
    gaps = np.linalg.norm(xy-np.roll(xy, 1, axis=0), axis=1)
    cuts = np.flatnonzero((jumps > 3*np.pi/beams) | (gaps > .20))
    if not len(cuts):
        return [xy]
    # Rotate the seam to a gap so that a wall behind the robot counts once.
    return np.split(np.roll(xy, -int(cuts[0]), axis=0), cuts[1:]-cuts[0])


class CloudForce:
    no_safe_steps = 0

    def prepare_backend(self):
        pass

    def scan(self, state, points):
        self.segments = surfaces(points, state[:2], self.beams)

    def repulsion(self, q):
        # The original force sums one nearest normal per rectangle. Approximate
        # this by one nearest return per continuous *visible* surface.
        rep = np.zeros(2)
        closest = np.inf
        q = np.asarray(q)
        for piece in self.segments:
            delta = q-piece
            sq = np.einsum("ij,ij->i", delta, delta)
            i = int(sq.argmin())
            d = math.sqrt(sq[i])
            gap = d-RADIUS
            closest = min(closest, gap)
            if 0 < gap < self.p.influence:
                rep += self.p.k_rep*(1/gap-1/self.p.influence)*delta[i]/(gap**2*d)
        return rep, closest


class ScanAPF(CloudForce, APF):
    def __init__(self, goal, config):
        super().__init__(SimpleNamespace(goal=goal, rectangles=()),
                         force_parameters(config.local_control, config.apf_profile))
        self.slow = config.apf_profile == "slow"
        self.beams = config.beams
        self.targets, self.modes = [], []
        self.index = 0
        self.poses = None
        self.mode = config.local_control
        if self.mode == "virtual":
            self.detector = Stagnation(self.p)

    def stuck(self, state, points):
        self.scan(state, points)
        q = state[:2]
        rep, gap = self.repulsion(q)
        force = self.force(q, self.goal, rep)
        angle = abs(wrap(math.atan2(force[1], force[0])-state[2])) if math.hypot(*force)>1.e-9 else 0.
        return self.detector.update(tuple(q), math.dist(q, self.goal), gap, angle)

    def set_path(self, path):
        self.poses = route_poses(path, spacing=.08)
        self.index = 0

    def waypoint(self, q, points):
        if self.poses is None:
            return self.goal
        window = self.poses[self.index:self.index+7, :2]
        self.index += int(np.argmin(np.linalg.norm(window-q, axis=1)))
        ahead = self.poses[self.index:self.index+45, :2]
        # Do not point the attractive force across an observed wall.
        if points is not None and points.size:
            ray = ahead-q
            near = points.T-q
            denom = np.maximum(1.e-9, np.sum(ray**2, axis=1))
            dot = near @ ray.T
            frac = np.clip(dot/denom, 0., 1.)
            sq = np.sum(near**2, axis=1)[:, None] - 2*frac*dot + frac**2*denom
            clear = np.flatnonzero(np.min(sq, axis=0) > (RADIUS+.12)**2)
            if len(clear):
                return ahead[clear[-1]]
            return ahead[min(5, len(ahead)-1)]
        return ahead[-1]

    def command_from_points(self, state, previous, points):
        self.scan(state, points)
        target = self.waypoint(state[:2], points)
        self.targets.append(target)
        self.modes.append("guide" if self.poses is not None else "apf")
        rep, gap = self.repulsion(state[:2])
        attraction = target
        if self.poses is not None:
            # The near waypoint sets direction. Preserve goal-scale attraction
            # at jambs, where shortening the vector can create a false minimum.
            delta = np.asarray(target) - state[:2]
            strength = min(8.5, math.dist(state[:2], self.goal))
            attraction = state[:2] + delta * (strength / max(np.linalg.norm(delta), .01))
        force = self.force(state[:2], attraction, rep) if gap > 0 else (0., 0.)
        v, w = velocity(force, state[2], previous, self.p)
        if self.slow:
            # Limit approach speed while preserving the actuator braking limit.
            # A small positive cap still allows progress through tight gaps.
            v = min(v, max(previous[0]-.15, .12, 2.*(gap-.10)))
        return v, w


class ScanWall(CloudForce, WallAPF):
    """Keep the course stall trigger, side, velocity and leave conditions."""
    def __init__(self, goal, config):
        super().__init__(SimpleNamespace(goal=goal, rectangles=()), Wall())
        self.beams = config.beams
        self.targets, self.modes = [], []

    def refresh(self, q):
        if not self.segments:
            self.resume()
            return False
        pieces = [LineString(p) if len(p)>1 else Point(p[0]) for p in self.segments]
        self.obstacles = GeometryCollection(pieces)
        shape = self.obstacles.buffer(RADIUS+self.p.stand_off)
        self.rings = [part.exterior for part in getattr(shape, "geoms", [shape])]
        self.ring = min(self.rings, key=Point(q).distance)
        return True

    def start(self, q, heading, gap):
        if self.refresh(q):
            self.select_side(q, heading)

    def completed_loop(self, q):
        # The contour in a scan shrinks as the wall becomes occluded. Its
        # perimeter is not the distance to circumnavigate the entire obstacle.
        return self.travel > 4. and math.dist(q, self.hit) < .35

    def command_from_points(self, state, previous, points):
        self.scan(state, points)
        if self.mode == "wall":
            self.refresh(state[:2])
        action = self.decide(state, previous)
        self.targets.append(self.target)
        self.modes.append(self.mode)
        return action


def build_force(goal, config):
    cls = ScanWall if config.local_control == "wall" else ScanAPF
    return cls(goal, config)
