from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class RRTParameters:
    step_size: float = 0.7
    max_iterations: int = 5000
    goal_bias: float = 0.1
    path_margin: float = 0.22
    lookahead: float = 0.5
    cruise_speed: float = 0.8
    linear_acceleration: float = 1.5
    angular_acceleration: float = 3.0
    safety_margin: float = 0.04
    passage_bias: float = 0.15

    def __post_init__(self):
        positive = (self.step_size, self.max_iterations, self.lookahead,
                    self.cruise_speed, self.linear_acceleration, self.angular_acceleration)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("RRT distances, iteration count, speed and accelerations must be positive")
        if not isinstance(self.max_iterations, int):
            raise ValueError("max_iterations must be an integer")
        if not 0 <= self.goal_bias <= 1 or not 0 <= self.passage_bias <= 1:
            raise ValueError("goal_bias and passage_bias must be in [0,1]")
        if self.cruise_speed > 1:
            raise ValueError("cruise_speed must be in (0,1]")
        if self.linear_acceleration > 1.5 or self.angular_acceleration > 3.0:
            raise ValueError("Accelerations exceed simulator limits (1.5, 3.0)")
        if not np.isfinite(self.path_margin) or not 0 <= self.safety_margin < self.path_margin:
            raise ValueError("Require 0 <= safety_margin < path_margin")

    def dict(self):
        return asdict(self)
