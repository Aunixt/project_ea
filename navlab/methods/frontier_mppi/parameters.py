from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Parameters:
    range_m: float = 6.
    beams: int = 240
    cell: float = .1
    max_iterations: int = 360
    refresh_m: float = 2.2
    policy: str = "wide"

    def __post_init__(self):
        if self.policy not in ("basic", "wide", "lookahead", "steady"):
            raise ValueError("Expected basic, wide, lookahead or steady frontier scoring")
        if self.cell not in (.05, .1) or self.beams < 60 or not 2 <= self.range_m <= 20:
            raise ValueError("Use 5 or 10 cm cells, at least 60 rays and range 2–20 m")
        if self.max_iterations < 1 or not 0 < self.refresh_m < 10:
            raise ValueError("Invalid search budget or refresh distance")

    def local(self):
        from ..exact_mppi.parameters import Parameters as LocalParameters

        return LocalParameters(range_m=self.range_m, beams=self.beams, footprint="circle",
                               time_steps=15, batch_size=1024, profile="paired",
                               steering_accel=1.5, cruise_fraction=.75, paired_margin=.34)

    def dict(self):
        return {**asdict(self), "controller": self.local().dict()}
