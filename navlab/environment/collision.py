"""Ground-truth geometry, independent of planner prediction or safety margins."""
import math

from .worlds import RADIUS


def moving_clearance(start, end, before, after):
    """Minimum signed disc clearance during a linear simulator step."""
    closest = math.inf
    for a, b in zip(before.obstacles, after.obstacles, strict=True):
        x, y = start[0]-a.position[0], start[1]-a.position[1]
        dx, dy = end[0]-b.position[0]-x, end[1]-b.position[1]-y
        squared = dx*dx + dy*dy
        t = max(0., min(1., -(x*dx+y*dy)/squared)) if squared else 0.
        closest = min(closest, math.hypot(x+t*dx, y+t*dy) - (RADIUS+a.radius))
    return closest
