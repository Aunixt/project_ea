"""Shared, state-based trigger for the two independently selectable variants."""
from collections import deque
from dataclasses import dataclass
from math import dist, atan2, hypot

from .planner import APF, velocity
from .parameters import Parameters
from ...environment.worlds import wrap


@dataclass(frozen=True)
class RecoveryParameters(Parameters):
    window: int = 30
    displacement: float = 0.12
    progress: float = 0.08
    confirm: int = 5
    loop_window: int = 80
    loop_radius: float = 1.5
    cooldown: int = 10


class Stagnation:
    def __init__(self, p):
        self.p = p
        self.history = deque(maxlen=p.loop_window + 1)
        self.reset(0)

    def reset(self, cooldown):
        self.history.clear()
        self.count = 0
        self.cooldown = cooldown

    def update(self, q, distance, gap, angle):
        """Check a short near-stop and, separately, repeated motion in one area."""
        p = self.p
        if self.cooldown:
            self.cooldown -= 1
            return False
        self.history.append((q, distance, angle))
        if len(self.history) <= p.window or gap > p.influence or distance <= 0.5:
            self.count = 0
            return False
        h = self.history
        start, old, _ = h[-p.window-1]
        short = (dist(q, start) < p.displacement and
                 old - min(x[1] for x in list(h)[-p.window-1:]) < p.progress)
        # A normal in-place turn also has zero translation.
        turning = angle > 0.25 and h[-6][2] - angle > 0.15
        loop = (len(h) == h.maxlen and
                min(x[1] for x in list(h)[:p.window]) - min(x[1] for x in h) < p.progress
                and all(dist(q, x[0]) < p.loop_radius for x in h))
        self.count = self.count + 1 if (short and not turning) or loop else 0
        return self.count >= p.confirm


class RecoveringAPF(APF):
    def __init__(self, scene, parameters):
        super().__init__(scene, parameters)
        self.detector = Stagnation(parameters)
        self.mode = "apf"
        self.target = self.goal
        self.triggers = 0

    def resume(self):
        self.mode = "apf"
        self.target = self.goal
        self.detector.reset(self.p.cooldown)

    def decide(self, state, previous, observation=None):
        q = float(state[0]), float(state[1])
        heading = state[2]
        rep, gap = self.repulsion(q)
        if gap <= 0:
            return velocity((0., 0.), heading, previous, self.p)
        force = self.force(q, self.goal, rep)
        if self.mode == "apf":
            angle = abs(wrap(atan2(force[1], force[0])-heading)) if hypot(*force) > 1e-9 else 0.
            if self.detector.update(q, dist(q, self.goal), gap, angle):
                self.triggers += 1
                self.start(q, heading, gap)
        if self.mode != "apf":
            command = self.recover(q, heading, previous, rep)
            if command is not None:
                return command
        return velocity(force, heading, previous, self.p)
