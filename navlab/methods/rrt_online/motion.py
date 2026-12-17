"""Motion scoring for RRT-guided DWA, using only the current observation."""
import numpy as np

from ...environment.worlds import RADIUS
from ..dwa import DWA


def dense_path(path, spacing=0.2):
    """Preserve corners while matching the nominal A* grid resolution for DWA."""
    points = [path[0]]
    for a, b in zip(path, path[1:]):
        n = int(np.ceil(np.linalg.norm(b-a)/spacing))
        if n:
            points.extend(np.linspace(a, b, n+1)[1:])
    return np.asarray(points)


def predicted_clearance(position, trajectories, observation, predict, *, buffer_rate=0.):
    """Minimum relative segment distance per candidate, including the first step."""
    times = observation.dt*np.arange(1, trajectories.shape[1]+1)
    gaps = np.full(len(trajectories), np.inf)
    for obstacle in observation.obstacles:
        relative = trajectories - obstacle.position
        if predict:
            relative -= times[:, None] * np.asarray(obstacle.velocity)
        start = np.empty_like(relative)
        start[:, 0] = position-np.asarray(obstacle.position)
        start[:, 1:] = relative[:, :-1]
        delta = relative-start
        dx, dy = delta[:, :, 0], delta[:, :, 1]
        x, y = start[:, :, 0], start[:, :, 1]
        fraction = np.clip(-(x*dx+y*dy)/np.maximum(dx*dx+dy*dy,1e-18),0.,1.)
        squared = (x+fraction*dx)**2 + (y+fraction*dy)**2
        if buffer_rate:
            # Use each segment's end time to cover the entire interval.
            # Apply the buffer BEFORE reducing: the riskiest segment can change.
            distance = (np.sqrt(squared) - times*buffer_rate).min(axis=1)
        else:
            distance = np.sqrt(squared.min(axis=1))
        gap = distance - (RADIUS+obstacle.radius)
        gaps = np.minimum(gaps, gap)
    return gaps


class MotionDWA(DWA):
    def __init__(self, scene, parameters, path, motion, *, buffer_rate=0.):
        super().__init__(scene, parameters, path)
        self.predict = motion == "predict"
        self.buffer_rate = buffer_rate

    def moving_cost(self, position, trajectories, observation):
        gap = predicted_clearance(position, trajectories, observation, self.predict,
                                  buffer_rate=self.buffer_rate)
        # Same margin and soft penalty for both treatments. Only extrapolation differs.
        penalty = 2.5*np.maximum(0., 0.85-gap)**2
        # Head-on symmetry otherwise rewards braking to a standstill. When
        # the route ahead is blocked, prefer some lateral motion over stopping.
        # Use the same current-position rule in both models, with no future data.
        axis = self.path[-1] - position
        axis = axis / max(np.linalg.norm(axis), 1e-9)
        normal = np.array([-axis[1], axis[0]])
        lateral = (trajectories[:, -1] - position) @ normal
        for obstacle in observation.obstacles:
            delta = np.asarray(obstacle.position) - position
            ahead, offset = delta @ axis, delta @ normal
            if 0 < ahead < 3.8 and abs(offset) < 0.55:
                penalty += 1.5*np.maximum(0., 0.85 - np.abs(lateral-offset))
        penalty[gap <= self.p.safety_margin] = np.inf
        return penalty
