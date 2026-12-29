"""Black-box counterfactual: vary the hidden exit, replay the same pose stream."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from navlab.methods.lidar_cross import build, Parameters
from .frontier_report import save
from .frontier_scenes import fixture
from .lidar_cross import METHODS


def check(method, seed=67000, algorithm_seed=17, **overrides):
    planner, local = method.split("_")
    params = Parameters(route_search=planner, local_control=local, **overrides)
    worlds = [fixture(kind, seed) for kind in ("fork_middle", "fork_top")]
    agents = [build(scene, params, algorithm_seed)[0] for scene in worlds]
    for a in agents:
        a.prepare_backend()
    pose = np.array(worlds[0].start, float)
    previous = np.zeros(2)
    digest = sha256()
    for tick in range(110):
        scans = [a.sensor.points(pose) for a in agents]
        if not np.array_equal(*scans):
            break
        actions = [a.decide(pose.copy(), previous.copy()) for a in agents]
        np.testing.assert_array_equal(*actions)
        np.testing.assert_array_equal(*(a.agent.grid.cells for a in agents))
        np.testing.assert_array_equal(*(a.path for a in agents))
        digest.update(np.asarray(actions[0]).tobytes())
        digest.update(agents[0].path.tobytes())
        # This is an input-isolation test. All methods receive an identical
        # straight odometry prefix; their outputs are deliberately not applied.
        previous[0] = min(1., previous[0]+.15)
        pose[0] += .1*previous[0]
    else:
        raise AssertionError("The hidden exit must eventually be visible")
    if tick < 40:
        raise AssertionError("Expected at least 4 s of common sensor inputs")
    return dict(configuration=method, seed=seed, algorithm_seed=algorithm_seed,
                horizon=params.dwa_horizon if local == "dwa" else "",
                force=params.apf_profile if local == "apf" else "",
                same_steps=tick, first_different_scan_s=tick/10., routes=len(agents[0].agent.events),
                commands_and_routes_sha256=digest.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = [check(m) for m in METHODS]
    for solver in ("astar", "rrt"):
        results.append(check(solver+"_dwa", dwa_horizon=1.5))
        results.append(check(solver+"_apf", apf_profile="slow"))
    save(results, args.out)
    print(len(results), "variants with equal commands, maps and guides through",
          min(r["same_steps"] for r in results), "observations")
