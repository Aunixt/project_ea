from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Parameters:
    horizon: float = 2.0
    linear_acceleration: float = 1.5
    angular_acceleration: float = 3.0
    v_samples: int = 7
    w_samples: int = 13
    safety_margin: float = 0.07
    obstacle_weight: float = 0.4
    goal_weight: float = 2.5
    heading_weight: float = 0.6
    speed_weight: float = 0.35
    turn_weight: float = 0.05
    lookahead: float = 2.5

    def dict(self):
        return asdict(self)
