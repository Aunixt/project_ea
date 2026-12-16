"""RRT-Connect global guidance with the team's unmodified DWA sampling and weights."""
from dataclasses import dataclass, field

import numpy as np

from ..dwa import DWA, Parameters as LocalParameters
from ..rrt_connect import rrt_connect
from ..rrt_connect.parameters import RRTParameters
from .motion import MotionDWA


@dataclass(frozen=True)
class Parameters(RRTParameters):
    local: LocalParameters = field(default_factory=LocalParameters)
    motion: str = "ignore"

    def __post_init__(self):
        super().__post_init__()
        if self.motion not in ("ignore", "reactive", "predict"):
            raise ValueError("Unknown moving obstacle model")


def dense_path(path, spacing=0.2):
    """Preserve corners while matching the nominal A* grid resolution for DWA."""
    points = [path[0]]
    for a, b in zip(path, path[1:]):
        n = int(np.ceil(np.linalg.norm(b-a)/spacing))
        if n:
            points.extend(np.linspace(a, b, n+1)[1:])
    return np.asarray(points)


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed)
    guide = dense_path(path)
    if parameters.motion == "ignore":
        controller = DWA(scene, parameters.local, guide)
    else:
        controller = MotionDWA(scene, parameters.local, guide, parameters.motion)
    return controller, path
