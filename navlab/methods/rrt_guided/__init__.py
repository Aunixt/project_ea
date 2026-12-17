"""RRT with optional paired-passage sampling and curvature-limited pursuit."""
from dataclasses import dataclass
import math

import numpy as np

from ...environment.worlds import clearance
from ..rrt_connect import PurePursuit, rrt_connect
from ..rrt_connect.parameters import RRTParameters


@dataclass(frozen=True)
class Parameters(RRTParameters):
    # Keep cruise_speed at its baseline value for the planning clearance reserve.
    speed_limit: float = 1.0
    lateral_acceleration: float = 0.85
    adaptive_sampling: bool = True
    adaptive_speed: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.speed_limit <= 1:
            raise ValueError("speed_limit must be in (0, 1]")
        if not math.isfinite(self.lateral_acceleration) or self.lateral_acceleration <= 0:
            raise ValueError("lateral_acceleration must be positive and finite")


class AdaptivePursuit(PurePursuit):
    def speed_limit(self, position, target, curvature):
        p = self.p
        if not p.adaptive_speed:
            return p.speed_limit
        # Soft caps. The parent's acceleration clamp and swept braking test still apply.
        curve_cap = math.sqrt(p.lateral_acceleration / max(abs(curvature), 1e-9))
        gap = float(np.min(clearance(np.array([position, target]), self.scene.rectangles)))
        gap_cap = math.sqrt(2*p.linear_acceleration*max(0., gap-p.safety_margin))
        return min(p.speed_limit, curve_cap, gap_cap)


def build(scene, parameters, seed):
    path = rrt_connect(scene, parameters, seed, adaptive=parameters.adaptive_sampling,
                       guided=parameters.adaptive_sampling)
    return AdaptivePursuit(scene, parameters, path), path
