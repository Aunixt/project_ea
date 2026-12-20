"""Differential-drive tracking with braking rollout checks."""
import math

import numpy as np

from ...environment.swept_disc import SweptDisc
from ...environment.worlds import DT, wrap


class PurePursuit:
    """Polyline Pure Pursuit with turn-in-place and checked braking fallback.

    kappa=2*sin(alpha)/distance, omega=v*kappa. Sharp heading errors are
    handled by stopping and turning, which is valid for this circular diff robot.
    The final orientation is unconstrained, matching the existing success rule.
    """
    def __init__(self, scene, parameters, path):
        self.scene, self.p = scene, parameters
        self.path = np.asarray(path, float)
        if (self.path.ndim != 2 or self.path.shape[1] != 2 or not len(self.path)
                or not np.isfinite(self.path).all()):
            raise ValueError("Expected nonempty N x 2 path")
        # Parameterize by distance along the polyline, independent of how the
        # planner subdivides a straight edge. Repeated vertices have no length.
        lengths = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.path = self.path[np.r_[True, lengths > 0]]
        lengths = lengths[lengths > 0]
        self.arclength = np.r_[0., np.cumsum(lengths)]
        self.direction = np.diff(self.path, axis=0) / lengths[:, None]
        self.progress = 0.
        self.no_safe_steps = 0
        self.clear = SweptDisc(scene.rectangles, parameters.safety_margin).clear
        self.dv = parameters.linear_acceleration*DT
        self.dw = parameters.angular_acceleration*DT

    def _braked_velocity(self, v, w):
        return max(0., v-self.dv), math.copysign(max(0., abs(w)-self.dw), w)

    def _brake(self, action):
        return np.array(self._braked_velocity(*action))

    def _safe(self, state, action):
        # Check each Euler segment through the final translational braking
        # step. Once v is zero, rotation does not alter a disc's footprint.
        x, y, theta = map(float, state)
        v, w = map(float, action)
        while True:
            nx, ny = x+v*DT*math.cos(theta), y+v*DT*math.sin(theta)
            if not self.clear((x, y), (nx, ny)):
                return False
            if v <= self.dv:
                return True
            x, y, theta = nx, ny, theta+w*DT
            v, w = self._braked_velocity(v, w)

    def _point_at(self, distance):
        if distance >= self.arclength[-1]:
            return self.path[-1]
        i = int(np.searchsorted(self.arclength, distance, side="right")) - 1
        return self.path[i] + (distance-self.arclength[i])*self.direction[i]

    def _target(self, position):
        # Project onto nearby forward segments only. A spatially close return
        # branch of a U-shaped path must not advance the tracker across a wall.
        start = self.progress
        end = start + 2*self.p.lookahead
        first = int(np.searchsorted(self.arclength, start, side="right")) - 1
        best = math.inf
        for i in range(first, len(self.direction)):
            base = self.arclength[i]
            if base >= end:
                break
            delta = position-self.path[i]
            along = base + delta @ self.direction[i]
            s = max(start, base, min(along, end, self.arclength[i+1]))
            distance = math.hypot(*(delta - (s-base)*self.direction[i]))
            if distance < best:
                best, self.progress = distance, s

        aim = min(self.arclength[-1], self.progress+self.p.lookahead)
        while aim > self.progress:
            point = self._point_at(aim)
            if self.clear(position, point):
                return point
            aim -= 0.05
        nearest = self._point_at(self.progress)
        return nearest if self.clear(position, nearest) else None

    def speed_limit(self, position, target, curvature):
        return self.p.cruise_speed

    def decide(self, state, previous, observation=None):
        p = self.p
        target = self._target(state[:2])
        if target is None:
            self.no_safe_steps += 1
            return self._brake(previous)
        delta = target-state[:2]
        distance = math.hypot(*delta)
        if distance < 1e-12:
            return self._brake(previous)
        alpha = wrap(math.atan2(delta[1], delta[0])-state[2])
        curvature = 2.*math.sin(alpha)/max(distance, 0.05)
        limit = self.speed_limit(state[:2], target, curvature)
        speed = limit*min(1., distance/p.lookahead)*max(0., math.cos(alpha))**3
        if abs(alpha) > 0.6:
            speed = 0.
            omega = 2.*alpha
        else:
            omega = 2.*speed*math.sin(alpha)/max(distance, 0.05)
        v, w = previous
        action = np.array([min(1., v+self.dv, max(0., v-self.dv, speed)),
                           min(1.5, w+self.dw, max(-1.5, w-self.dw, omega))])
        if self._safe(state, action):
            return action
        self.no_safe_steps += 1
        return self._brake(previous)
