from dataclasses import asdict, dataclass

import numpy as np

from ...environment.worlds import (
    DT,
    GOAL_TOLERANCE,
    MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED,
    clearance,
    line_clear,
)


@dataclass(frozen=True)
class Parameters:
    horizon: float = 3.0
    linear_acceleration: float = 1.5
    angular_acceleration: float = 3.0
    v_samples: int = 7
    w_samples: int = 13
    safety_margin: float = 0.07
    clearance_scale: float = 0.5
    obstacle_weight: float = 0.4
    heading_weight: float = 0.6
    speed_weight: float = 0.35
    lookahead: float = 2.5
    path_weight: float = 0.0
    path_cost_mode: str = "end"

    def __post_init__(self):
        if self.path_cost_mode not in ("end", "mean", "max"):
            raise ValueError("path_cost_mode must be end, mean or max")
        ticks = self.horizon / DT
        if not np.isfinite(ticks) or ticks < 1 or abs(ticks - round(ticks)) > 1e-8:
            raise ValueError("horizon must be a positive multiple of DT")
        if not np.isfinite(self.path_weight) or self.path_weight < 0:
            raise ValueError("path_weight must be finite and nonnegative")
        if self.linear_acceleration <= 0 or self.angular_acceleration <= 0:
            raise ValueError("Braking requires positive acceleration limits")

    def dict(self):
        return asdict(self)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def path_distance(points, path):
    """Shortest distance in metres to the polyline, including its endpoints."""
    if len(path) == 1:
        return np.linalg.norm(points - path[0], axis=1)
    segments = np.diff(path, axis=0)
    relative = points[:, None, :] - path[:-1]
    squared_length = np.sum(segments**2, axis=1)
    projection = np.einsum("ijk,jk->ij", relative, segments)
    fraction = np.divide(projection, squared_length, out=np.zeros_like(projection, dtype=float),
                         where=squared_length > 0)
    error = relative - np.clip(fraction, 0, 1)[..., None] * segments
    return np.sqrt(np.min(np.einsum("ijk,ijk->ij", error, error), axis=1))


def path_cost(trajectories, path, mode):
    """Aggregate future point-to-polyline distances per candidate, in metres."""
    if mode == "end":
        return path_distance(trajectories[:, -1], path)
    distances = path_distance(trajectories.reshape(-1, 2), path).reshape(trajectories.shape[:2])
    if mode == "mean":
        return distances.mean(axis=1)
    if mode == "max":
        return distances.max(axis=1)
    raise ValueError(mode)


class DWA:
    """Roll out reachable velocities toward the goal or an A* waypoint."""

    def __init__(self, scene, parameters, path=None):
        self.scene = scene
        self.p = parameters
        self.path = path
        if parameters.path_weight and path is None:
            raise ValueError("A positive path weight requires a global path")
        if path is not None:
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            self.arc_length = np.r_[0.0, np.cumsum(lengths)]
        self.progress = 0
        self.no_safe_steps = 0
        self.candidate_counts = (0, 0, 0)

    def target(self, state):
        if self.path is None:
            return np.asarray(self.scene.goal[:2])
        position = state[:2]
        target = self.path[self.progress]
        nearest_distance = np.linalg.norm(target - position)
        # Advance only through the forward lookahead on the visible side of obstacles.
        for index in range(self.progress + 1, len(self.path)):
            point = self.path[index]
            distance = np.linalg.norm(point - position)
            if distance > self.p.lookahead:
                break
            if line_clear(position, point, self.scene.rectangles, 0.12):
                target = point
                if distance < nearest_distance:
                    nearest_distance = distance
                    self.progress = index
        return target

    def _velocity_window(self, previous):
        max_change = DT * np.array([self.p.linear_acceleration, self.p.angular_acceleration])
        lower = np.maximum(previous - max_change, [0.0, -MAX_ANGULAR_SPEED])
        upper = np.minimum(previous + max_change, [MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED])
        return lower, upper

    def _predict(self, state, candidates):
        """Batch forward-Euler rollouts using the same update as IR-SIM."""
        steps = max(1, round(self.p.horizon / DT))
        linear = candidates[:, 0, None]
        heading_change = candidates[:, 1, None] * DT
        headings = state[2] + heading_change * np.arange(steps)
        distances = linear * DT
        x = state[0] + np.cumsum(distances * np.cos(headings), axis=1)
        y = state[1] + np.cumsum(distances * np.sin(headings), axis=1)
        return np.stack([x, y], axis=-1), headings + heading_change

    def _braking_safe(self, state, candidates):
        """Execute one command, then brake both velocities toward zero at each tick."""
        dv = self.p.linear_acceleration * DT
        dw = self.p.angular_acceleration * DT
        # Once translation stops, rotation cannot move a circular footprint.
        ticks = np.arange(max(1, int(np.ceil(candidates[:, 0].max() / dv))))
        linear = np.maximum(candidates[:, 0, None] - ticks * dv, 0.0)
        omega = candidates[:, 1, None]
        angular = np.sign(omega) * np.maximum(np.abs(omega) - ticks * dw, 0.0)
        angles = state[2] + DT * (np.cumsum(angular, axis=1) - angular)
        travel = DT * linear
        offsets = travel[..., None] * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        positions = state[:2] + np.cumsum(offsets, axis=1)
        end = clearance(positions, self.scene.rectangles)
        start = np.empty_like(end)
        start[:, 0] = clearance(state[:2], self.scene.rectangles)
        start[:, 1:] = end[:, :-1]
        # Clearance is 1-Lipschitz. The two endpoint bounds cover each swept segment.
        lower_bound = (start + end - travel) / 2
        return np.all(lower_bound > self.p.safety_margin, axis=1)

    def _score(self, trajectories, headings, free_distance, linear, target):
        to_target = target - trajectories
        bearings = np.arctan2(to_target[..., 1], to_target[..., 0])
        heading_error = np.abs(wrap(headings - bearings))
        heading_score = 1.0 - np.mean(heading_error, axis=1) / np.pi
        # A rollout through the target disk has already achieved its heading objective.
        reaches_target = np.any(np.sum(to_target ** 2, axis=2) < GOAL_TOLERANCE**2, axis=1)
        heading_score[reaches_target] = 1.0
        clearance_score = np.clip(free_distance / self.p.clearance_scale, 0.0, 1.0)
        # Express speed relative to the viable choices in this control cycle.
        fastest = np.max(linear)
        speed_score = linear / fastest if fastest > 0.0 else linear
        scores = (
            self.p.heading_weight * heading_score
            + self.p.obstacle_weight * clearance_score
            + self.p.speed_weight * speed_score
        )
        if self.p.path_weight:
            # Restrict matching to the upcoming path to avoid jumping across a U-turn.
            reach = self.arc_length[self.progress] + MAX_LINEAR_SPEED * self.p.horizon + self.p.lookahead
            stop = np.searchsorted(self.arc_length, reach, side="right")
            local_path = self.path[self.progress:stop + 1]
            scores -= self.p.path_weight * path_cost(trajectories, local_path, self.p.path_cost_mode)
        return scores

    def decide(self, state, previous):
        target = self.target(state)
        lower, upper = self._velocity_window(previous)
        linear_samples = np.linspace(lower[0], upper[0], self.p.v_samples)
        angular_samples = np.linspace(lower[1], upper[1], self.p.w_samples)
        current_linear = np.clip(previous[0], lower[0], upper[0])
        straightest = np.clip(0.0, lower[1], upper[1])
        linear_samples = np.unique(np.append(linear_samples, current_linear))
        angular_samples = np.unique(np.append(angular_samples, straightest))
        linear, angular = np.meshgrid(linear_samples, angular_samples, indexing="ij")
        candidates = np.column_stack([linear.ravel(), angular.ravel()])

        trajectories, headings = self._predict(state, candidates)
        free_distance = np.min(clearance(trajectories, self.scene.rectangles), axis=1)
        safe = np.flatnonzero(free_distance > self.p.safety_margin)
        clear_count = safe.size
        if safe.size:
            safe = safe[self._braking_safe(state, candidates[safe])]
        self.candidate_counts = (len(candidates), clear_count, safe.size)
        if safe.size == 0:
            self.no_safe_steps += 1
            return np.array([lower[0], straightest])

        scores = self._score(
            trajectories[safe],
            headings[safe],
            free_distance[safe],
            candidates[safe, 0],
            target,
        )
        return candidates[safe[np.argmax(scores)]]
