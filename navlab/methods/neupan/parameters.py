from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Parameters:
    beams: int = 240
    range_m: float = 6.0
    d_min: float = 0.15
    d_max: float = 0.45
    guidance: str = "direct"

    def dict(self):
        return asdict(self)
