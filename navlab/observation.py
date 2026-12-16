"""Immutable observations for one control step, in metres and seconds."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MovingObstacle:
    id: int
    position: tuple[float, float]
    velocity: tuple[float, float]
    radius: float


@dataclass(frozen=True)
class Observation:
    time: float
    dt: float
    obstacles: tuple[MovingObstacle, ...] = ()
