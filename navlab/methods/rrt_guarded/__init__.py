"""Predictive RRT + DWA with a time-dependent clearance buffer."""
from dataclasses import dataclass
import math

from ..rrt_connect import rrt_connect
from ..rrt_dwa import dense_path
from ..rrt_dwa.motion import MotionDWA
from ..rrt_predictive import Parameters as PredictiveParameters


@dataclass(frozen=True)
class Parameters(PredictiveParameters):
    buffer_rate: float = 0.12  # Extra meters of separation per second of prediction.

    def __post_init__(self):
        super().__post_init__()
        if self.motion != "predict":
            raise ValueError("The prediction buffer requires velocity extrapolation")
        if not math.isfinite(self.buffer_rate) or self.buffer_rate < 0:
            raise ValueError("buffer_rate must be nonnegative and finite")


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed)
    controller = MotionDWA(scene, parameters.local, dense_path(path), parameters.motion,
                           buffer_rate=parameters.buffer_rate)
    return controller, path
