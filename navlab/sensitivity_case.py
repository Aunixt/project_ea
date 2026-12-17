"""Replay the first control split on the historical map using identical candidates."""
import numpy as np

from .planners import DWA, Parameters, path_cost
from .sensitivity import MODES, WEIGHT
from .worlds import DT, MAX_LINEAR_SPEED


class ScoreProbe(DWA):
    def _score(self, trajectories, headings, free_distance, linear, target):
        base = super()._score(trajectories, headings, free_distance, linear, target)
        reach = self.arc_length[self.progress] + MAX_LINEAR_SPEED*self.p.horizon + self.p.lookahead
        local = self.path[self.progress:np.searchsorted(self.arc_length, reach, side="right")+1]
        self.scores = {"none": base}
        for mode in MODES[1:]:
            self.scores[mode] = base - WEIGHT*path_cost(trajectories, local, mode)
        self.velocities = np.column_stack((linear, (headings[:, 1]-headings[:, 0])/DT))
        return base


def case_study(folder, scene, route, records):
    rows = {m: records["case", "random", 1009, "astar_dwa", m, 3.] for m in MODES}
    data = {}
    for mode, row in rows.items():
        with np.load(folder / "traces" / (row["trace_id"]+".npz")) as trace:
            data[mode] = trace["states"], trace["applied"]
    states, actions = data["none"]
    other = data["end"][1]
    n = min(len(other), len(actions))
    changes = np.flatnonzero(np.any(abs(actions[:n]-other[:n]) > 1e-8, axis=1))
    if not len(changes):
        return {}
    i = int(changes[0])
    np.testing.assert_allclose(states[:i+1], data["end"][0][:i+1], atol=1e-8)
    probe = ScoreProbe(scene, Parameters(), route)
    for state in states[:i]:
        probe.target(state)
    probe.decide(states[i], actions[i-1] if i else np.zeros(2))
    choices = {}
    for mode, scores in probe.scores.items():
        idx = int(np.argmax(scores))
        v, w = probe.velocities[idx]
        if mode in ("none", "end"):
            np.testing.assert_allclose([v, w], data[mode][1][i], atol=1e-8)
        choices[mode] = dict(v=float(v), omega=float(w), curvature=float(w/v) if v>1e-9 else None,
                             scores={k:float(s[idx]) for k,s in probe.scores.items()})
    return dict(t_s=i*DT, pose=states[i].tolist(), candidates=len(probe.velocities), choices=choices)
