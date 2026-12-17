"""Audit a doors comparison. Read unpacked CLI output or package it for distribution."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Point, box

from navlab.environment.doorways import DOOR_KINDS, DOOR_SEEDS, traffic
from navlab.environment.worlds import DT, RADIUS, generate
from navlab.methods import load_method
from .verify_p1 import check_episode, geometry, records, static_gap


def check_online(row, scene, trace):
    steps = trace["replan_steps"]
    success = trace["replan_ok"]
    waits = trace["wait_steps"]
    states = trace["states"]
    reasons = trace["replan_reasons"]
    assert int(row["replan_attempts"]) == len(steps) == len(success) == len(reasons)
    assert int(row["replan_successes"]) == success.sum()
    assert abs(float(row["wait_s"])-len(waits)*DT) < 1e-8
    n = int(row["steps"])
    for events in (steps, waits):
        assert ((events >= 0) & (events < n)).all() and (np.diff(events)>0).all()
    settings = json.loads(row["parameters_json"])
    before = np.vstack([[0., 0.], trace["actions"]])[waits]
    expected = np.sign(before)*np.maximum(0., abs(before)-np.array([.15, .30]))
    np.testing.assert_allclose(trace["actions"][waits], expected, atol=1e-8)
    walls = [box(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in scene.rectangles]
    assert {k for k in trace.files if k.startswith("route_")} == {f"route_{t}" for t in steps[success]}
    for t in steps[success]:
        path = trace[f"route_{t}"]
        np.testing.assert_allclose(path[[0, -1]], [states[t, :2], scene.goal[:2]])
        margin = settings["path_margin"]-1e-8
        assert static_gap(path, walls) >= margin
        for x, y, _, _, r in trace["moving_obstacles"][t]:
            assert geometry(path).distance(Point(x, y))-RADIUS-r >= margin
    if scene.kind == "door_wait":
        assert len(waits) and not len(steps)
    elif scene.kind == "door_detour":
        assert len(steps)==1 and success[0] and reasons[0]=="blocked"
        wall = states[abs(states[:, 0]-10.) < .4, 1]
        assert len(wall) and np.min(abs(wall-10.))>4
    else:
        assert len(steps) and not success.any() and (np.diff(steps)*DT >= settings["retry_seconds"]-1e-9).all()
        if scene.kind == "door_reopen":
            assert waits[-1] < n-1 and states[-1, 0]>17.
        else:
            assert np.max(states[:, 0]) < 9.2 and waits[-1]==n-1
    if len(steps):
        spec, = traffic(scene.kind, scene.seed)
        assert steps[0]*DT >= spec.stop_step*DT+settings["wait_seconds"]-1e-9
    assert bool(int(row["success"])) == (scene.kind!="door_closed")


def verify(folder, archive=None):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    rows = records(folder/"episodes.csv")
    # Original P3 archives used the predictor without online replanning.
    comparison = "rrt_guarded" if any(r["method"]=="rrt_guarded" for r in rows) else "rrt_cached"
    expected = {(kind, seed, method) for kind in DOOR_KINDS for seed in DOOR_SEEDS
                for method in (comparison, "rrt_online")}
    if archive:
        assert len(archive.namelist())==len(expected)
    for row in rows:
        kind, seed, method = row["scene"], int(row["seed"]), row["method"]
        expected.remove((kind, seed, method))
        scene = generate(kind, seed)
        assert int(row["algorithm_seed"])==17 and row["trace_id"]==f"{scene.name}__{method}__s17"
        if method=="rrt_guarded":
            params = load_method("rrt_online").Parameters().dict()
            for field in ("wait_seconds", "retry_seconds", "replan_iterations", "stall_seconds"):
                del params[field]
        else:
            params = load_method(method).Parameters().dict()
        assert json.loads(row["parameters_json"])==params
        filename = row["trace_id"]+".npz"
        file = BytesIO(archive.read(filename)) if archive else folder/"traces"/filename
        with np.load(file) as data:
            check_episode(row, scene, traffic(kind, seed), data)
            if method=="rrt_online":
                check_online(row, scene, data)
    assert not expected
    print("PASS", len(rows), "doorway episodes")
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pack-to", type=Path)
    args = parser.parse_args()
    folder = args.folder
    if args.pack_to:
        rows = verify(folder)
        args.pack_to.mkdir(parents=True, exist_ok=False)
        copyfile(folder/"episodes.csv", args.pack_to/"episodes.csv")
        with ZipFile(args.pack_to/"traces.zip","x") as z:
            for r in rows:
                name = r["trace_id"]+".npz"
                z.write(folder/"traces"/name, name)
        folder = args.pack_to
    if (folder/"traces.zip").exists():
        with ZipFile(folder/"traces.zip") as z:
            verify(folder, z)
    else:
        verify(folder)
