"""Simulator motion for open-field encounters and temporary or persistent blockages."""
from ..observation import MovingObstacle, Observation
from .doorways import DOOR_KINDS, PausingObstacle, traffic

DYNAMIC_KINDS = ("crossing", "head_on", "overtaking")
DYNAMIC_SEEDS = range(3000, 3005)


def initial_obstacles(kind, seed):
    if kind in DOOR_KINDS:
        return traffic(kind, seed)
    # Five offsets per family. All motion is along world axes with zero heading.
    shift = (-0.8, -0.2, 0., 0.2, 0.8)[seed % 5]
    if kind == "crossing":
        position, velocity = (10., 5.8 + shift), (0., 0.5)
    elif kind == "head_on":
        position, velocity = (16., 10. + shift), (-0.5, 0.)
    elif kind == "overtaking":
        position, velocity = (6., 10. + shift), (0.45, 0.)
    else:
        return ()
    return (MovingObstacle(0, position, velocity, 0.3),)


def obstacle_config(obstacle):
    return {"static": False, "kinematics": {"name": "omni"},
            "shape": {"name": "circle", "radius": obstacle.radius},
            "state": [*obstacle.position, 0.], "velocity": list(obstacle.velocity),
            "vel_min": [-1., -1.], "vel_max": [1., 1.]}


def observe(objects, specs, step, dt):
    """Observe simulator positions and the velocity in effect for this interval."""
    current = []
    for obj, spec in zip(objects, specs, strict=True):
        position = tuple(map(float, obj.state[:2, 0]))
        velocity = spec.velocity
        if (isinstance(spec, PausingObstacle) and step >= spec.stop_step
                and (spec.restart_step is None or step < spec.restart_step)):
            velocity = (0., 0.)
        # Stop before leaving the arena. No reaction to the robot.
        if any(not spec.radius <= p + v*dt <= 20-spec.radius
               for p, v in zip(position, velocity)):
            velocity = (0., 0.)
        current.append(MovingObstacle(spec.id, position, velocity, spec.radius))
    return Observation(step*dt, dt, tuple(current))
