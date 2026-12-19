from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Parameters:
    guidance: str = "rrt"
    batch_size: int = 128
    time_steps: int = 30
    beams: int = 240
    range_m: float = 6.0
    max_obs_num: int = 180
    reuse_stationary_failure: bool = False
    footprint: str = "polygon"
    profile: str = "base"
    cruise_fraction: float = 0.
    paired_margin: float = 0.32
    steering_accel: float = 3.

    def __post_init__(self):
        if not 0 <= self.cruise_fraction < 1 or not 0 < self.paired_margin <= 1:
            raise ValueError("Invalid cruise fraction or paired clearance margin")
        if not 0. < self.steering_accel <= 3.:
            raise ValueError("steering_accel must be in (0, 3]")
        if self.profile != "paired" and (self.cruise_fraction or self.paired_margin != 0.32
                                         or self.steering_accel != 3.):
            raise ValueError("Cruise proposals and paired margin require --profile paired")
        if self.profile not in ("base", "cruise", "smooth", "bounded", "paired"):
            raise ValueError("Unknown EXACT-MPPI profile")
        if self.profile == "paired" and self.batch_size % 2:
            raise ValueError("Paired steering requires an even batch size")
        if self.footprint not in ("polygon", "circle"):
            raise ValueError("footprint must be polygon or circle")
        if self.batch_size < 1 or self.time_steps < 10:
            raise ValueError("Expected a positive batch and at least 10 prediction steps")

    def dict(self):
        return asdict(self)
