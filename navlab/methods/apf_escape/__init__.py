"""APF with a fixed-side wall-following recovery mode."""
from dataclasses import dataclass
from math import atan2, dist

from shapely.geometry import Point, box, LineString
from shapely.ops import unary_union

from ..apf.planner import velocity
from ..apf.recovery import RecoveringAPF, RecoveryParameters
from ...environment.worlds import RADIUS, wrap


@dataclass(frozen=True)
class Parameters(RecoveryParameters):
    stand_off: float = 0.30
    lookahead: float = 0.35
    speed: float = 0.35
    min_travel: float = 0.8
    leave_progress: float = 0.10
    leave_frames: int = 3
    clear_ahead: float = 2.0


class WallAPF(RecoveringAPF):
    def __init__(self, scene, parameters):
        super().__init__(scene, parameters)
        self.hit = None
        self.side = 1
        self.obstacles = None

    def clear(self, q, b, margin):
        if min(*b, 20-b[0], 20-b[1]) <= RADIUS + margin:
            return False
        return LineString((q, b)).distance(self.obstacles) > RADIUS + margin

    def start(self, q, heading, gap):
        if not self.bounds:
            self.resume()
            return
        if self.obstacles is None:
            self.obstacles = unary_union([box(*b) for b in self.bounds])
            inflated = self.obstacles.buffer(RADIUS + self.p.stand_off)
            self.rings = [part.exterior for part in getattr(inflated, "geoms", [inflated])]
        self.select_side(q, heading)

    def select_side(self, q, heading):
        """Choose a direction on the available contour, from a map or a scan."""
        here = Point(q)
        self.ring = min(self.rings, key=here.distance)
        s = self.ring.project(here)

        def cost(sign):
            b = self.ahead(s, sign, self.p.lookahead)
            turn = abs(wrap(atan2(b[1]-q[1], b[0]-q[0])-heading))
            return (not self.clear(q, b, 0.04), turn)

        repeat = self.hit is not None and dist(q, self.hit) < 0.6
        self.side = -self.side if repeat else min((1, -1), key=cost)
        self.hit = self.last = q
        self.travel = self.leave = 0
        self.mode = "wall"

    def ahead(self, s, sign, length):
        return self.ring.interpolate((s+sign*length) % self.ring.length).coords[0]

    def completed_loop(self, q):
        return self.travel > self.ring.length + 1.0

    def recover(self, q, heading, previous, rep):
        self.travel += dist(q, self.last)
        self.last = q
        p = self.p
        distance = dist(q, self.goal)
        scale = min(1., p.clear_ahead / max(distance, 1e-9))
        ray = tuple(a + scale*(b-a) for a, b in zip(q, self.goal))
        leave = (self.travel >= p.min_travel and
                 distance < dist(self.hit, self.goal)-p.leave_progress and
                 self.clear(q, ray, 0.12))
        self.leave = self.leave+1 if leave else 0
        if self.leave >= p.leave_frames or self.completed_loop(q):
            self.resume()
            return None
        s = self.ring.project(Point(q))
        for factor in (1., 0.5, 0.25):
            b = self.ahead(s, self.side, factor * p.lookahead)
            if self.clear(q, b, 0.04):
                self.target = b
                return velocity((b[0]-q[0], b[1]-q[1]), heading, previous, p, p.speed)
        self.resume()
        return velocity((0., 0.), heading, previous, p)


def build(scene, parameters, seed):
    return WallAPF(scene, parameters), None


def trace_tag(parameters, seed):
    return f"k{parameters.k_rep:g}_v{parameters.speed:g}_s{seed}"
