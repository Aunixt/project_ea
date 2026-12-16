"""Command-line preset for RRT + constant-velocity predictive DWA."""
from dataclasses import dataclass

from ..rrt_dwa import Parameters as FusionParameters, build


@dataclass(frozen=True)
class Parameters(FusionParameters):
    motion: str = "predict"
