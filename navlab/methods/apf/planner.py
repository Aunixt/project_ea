"""Continuous-force APF for the project's static rectangular worlds."""
from math import atan2, cos, hypot

from ...environment.worlds import DT, RADIUS, wrap


def clip(x, low, high):
    return min(high, max(low, x))


def velocity(direction, heading, previous, p, speed=None):
    """Apply both actuator limits, even when the desired command is a stop."""
    fx, fy = direction
    norm = hypot(fx, fy)
    v = w = 0.0
    if norm > 1e-9:
        error = wrap(atan2(fy, fx) - heading)
        w = p.k_heading * error
        v = (p.k_speed * norm if speed is None else speed) * max(0., cos(error))
    dv, dw = 1.5 * DT, 3.0 * DT
    return (clip(v, max(0., previous[0]-dv), min(1., previous[0]+dv)),
            clip(w, max(-1.5, previous[1]-dw), min(1.5, previous[1]+dw)))


class APF:
    def __init__(self, scene, parameters):
        self.p = parameters
        self.goal = tuple(scene.goal[:2])
        self.bounds = [(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in scene.rectangles]

    def repulsion(self, q):
        """Sum all active normals. A single minimum would discard a door jamb."""
        x, y = q
        fx = fy = 0.
        closest = min(x, y, 20-x, 20-y) - RADIUS
        cutoff = self.p.influence
        for x0, y0, x1, y1 in self.bounds:
            dx = x - clip(x, x0, x1)
            dy = y - clip(y, y0, y1)
            distance = hypot(dx, dy)
            rho = distance - RADIUS
            closest = min(closest, rho)
            if 0 < rho < cutoff:
                gain = self.p.k_rep * (1/rho - 1/cutoff) / (rho*rho*distance)
                fx += gain * dx
                fy += gain * dy
        for d, nx, ny in ((x, 1, 0), (20-x, -1, 0), (y, 0, 1), (20-y, 0, -1)):
            rho = d - RADIUS
            if 0 < rho < cutoff:
                gain = self.p.k_rep * (1/rho - 1/cutoff) / (rho*rho)
                fx += gain * nx
                fy += gain * ny
        return (fx, fy), closest

    def force(self, q, target, repulsion):
        return (self.p.k_att * (target[0]-q[0]) + repulsion[0],
                self.p.k_att * (target[1]-q[1]) + repulsion[1])

    def decide(self, state, previous, observation=None):
        q = float(state[0]), float(state[1])
        rep, gap = self.repulsion(q)
        force = self.force(q, self.goal, rep) if gap > 0 else (0., 0.)
        return velocity(force, state[2], previous, self.p)
