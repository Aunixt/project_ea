"""Simulator-only doorway layouts and stop schedules. No future motion in observations."""
from dataclasses import dataclass

from ..observation import MovingObstacle

DOOR_KINDS = ("door_wait", "door_detour", "door_reopen", "door_closed")
DOOR_SEEDS = range(9100, 9105)


@dataclass(frozen=True)
class PausingObstacle(MovingObstacle):
    stop_step: int
    restart_step: int | None


def doorway(kind, seed):
    from .worlds import Scene
    i = seed % 5
    # At rest the inflated disc overlaps both inflated wall tips even
    # without a planning margin: hypot(.4, .64) < .37 + 2*RADIUS.
    half_gap = .56 + .02*i
    lower, upper = 10-half_gap, 10+half_gap
    # A second opening above or below the central door, or no alternative.
    bottom, top = 0., 20.
    if kind in ("door_wait", "door_detour"):
        if i%2:
            bottom = 6.0-.2*i
        else:
            top = 14.+.2*i
    walls = [[10., (bottom+lower)/2, .8, lower-bottom],
             [10., (upper+top)/2, .8, top-upper]]
    return Scene(kind, seed, [2., 10., 0.], [18., 10., 0.], walls)


def traffic(kind, seed):
    from .worlds import DT
    i = seed % 5
    speed = (-1)**i*(.4+.05*i)
    stop = 58 + i
    restart = {"door_wait": stop+5, "door_reopen": stop+70}.get(kind)
    return (PausingObstacle(0, (9.2, 10-speed*stop*DT), (0., speed), .37, stop, restart),)
