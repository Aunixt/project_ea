from dataclasses import asdict, dataclass

import numpy as np

from ...environment.worlds import DT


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
