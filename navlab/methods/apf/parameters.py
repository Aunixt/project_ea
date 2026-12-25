from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Parameters:
    k_att: float = 1.0
    k_rep: float = 3.0
    influence: float = 1.0
    k_speed: float = 0.30
    k_heading: float = 2.0

    def dict(self):
        return asdict(self)
