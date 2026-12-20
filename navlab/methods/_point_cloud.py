"""Reference paths and motion limits shared by the point-cloud controllers."""
import numpy as np

from ..environment.worlds import DT


def reference_path(scene, guidance, seed, shared_path=None):
    if guidance == "direct":
        return np.array([scene.start[:2], scene.goal[:2]])
    if guidance == "rrt":
        if shared_path is not None:
            return shared_path
        from .rrt_connect import Parameters, rrt_connect

        return rrt_connect(scene, Parameters(), seed=seed)
    raise ValueError(f"Unknown path guidance: {guidance}")


def route_poses(path, spacing):
    if len(path) == 1 or np.allclose(path, path[0]):
        return np.array([[*path[0], 0.0]])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    # Include every original corner while adding points on long segments.
    samples = np.unique(np.r_[np.arange(0, length[-1], spacing), length])
    points = np.column_stack([np.interp(samples, length, coordinate) for coordinate in path.T])
    direction = np.diff(points, axis=0)
    headings = np.arctan2(direction[:, 1], direction[:, 0])
    return np.column_stack([points, np.r_[headings, headings[-1]]])


def limit_command(action, previous):
    delta = DT * np.array([1.5, 3.0])
    lower = np.maximum([0.0, -1.5], previous - delta)
    upper = np.minimum([1.0, 1.5], previous + delta)
    return np.clip(action, lower, upper)
