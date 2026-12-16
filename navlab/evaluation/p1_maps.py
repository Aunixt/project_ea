"""P1 test fixtures. Only the simulator receives the obstacle motion specifications."""
import math

from ..environment.worlds import Scene
from ..observation import MovingObstacle


def gates(index, width, double=False):
    """Both ends are below the gate. Two walls require changes of direction."""
    centers = [(10., 8.1 + 0.72*index)]
    if double:
        centers = [(7., 11.5 + 0.44*index), (13., 7.7 - 0.38*index)]
    rectangles = []
    for x, y in centers:
        low, high = y-width/2, y+width/2
        rectangles.extend([[x, low/2, 1., low], [x, (20+high)/2, 1., 20-high]])
    start, goal = [2., 3., 0.], [18., 3., 0.]
    if index % 2:
        # Rotate half the fixtures by 90 degrees to exercise both orientations.
        rectangles = [[20-y, x, h, w] for x, y, w, h in rectangles]
        start, goal = [17., 2., math.pi/2], [17., 18., math.pi/2]
    name = "double" if double else "offset"
    return Scene(f"{name}{round(width*100)}", 5000+index, start, goal, rectangles)


def moving_case(kind, i):
    """Unseen encounters: vary speed, lateral offset and direction of crossing."""
    shift = (-0.65, 0.27, -0.12, 0.04, 0.5, -0.36, 0.16, -0.24, 0.72, -0.02)[i]
    speed = (0.35, 0.55, 0.7, 0.4, 0.6)[i % 5]
    if kind == "crossing":
        sign = 1 if i % 2 == 0 else -1
        x = 8.5 + 0.32*i
        position = (x, 10-sign*speed*(x-2+0.4)+shift)
        velocity = (0., sign*speed)
    elif kind == "head_on":
        position, velocity = (15.+0.24*i, 10.+shift), (-speed, 0.)
    elif kind == "overtaking":
        position, velocity = (5.5+0.14*i, 10.+shift), (0.65*speed, 0.)
    else:
        raise ValueError(kind)
    scene = Scene("new_"+kind, 6000+i, [2., 10., 0.], [18., 10., 0.], [])
    return scene, (MovingObstacle(0, position, velocity, 0.3),)
