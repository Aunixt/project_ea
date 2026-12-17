"""Verify saved experiments without running the controllers. Use plain Python, not -O."""
import argparse
import csv
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from shapely.geometry import LineString, Point, box

from navlab.evaluation.p1_experiment import schedule, sources
from navlab.evaluation.p1_sampling import BIASES, BUDGETS, WIDTHS


def records(file):
    with file.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def check_grid(rows):
    expected = {(f"offset{round(w*100)}_{5000+i}",w,b,seed,v) for w in WIDTHS
                for b in BUDGETS for seed in range(5) for i in range(10) for v in BIASES}
    for r in rows:
        budget = int(r["budget"])
        expected.remove((r["scene"],float(r["width_m"]),budget,int(r["seed"]),r["variant"]))
        assert 0 < int(r["iterations"]) <= budget and float(r["ms"]) >= 0
        assert int(r["edge_checks"]) >= int(r["nodes"])-2
        if int(r["success"]):
            assert float(r["length_m"]) >= 16 and float(r["clearance_m"]) >= .22-1e-9
        else:
            assert int(r["iterations"]) == budget and not r["length_m"]
    assert not expected


def geometry(xy):
    return LineString(xy) if len(xy)>1 else Point(xy[0])


def static_gap(xy, boxes):
    line = geometry(xy)
    wall = np.minimum(xy,20-xy).min()
    return min([wall]+[line.distance(o) for o in boxes])-.2


def check_episode(r, scene, movers, trace):
    n = int(r["steps"])
    states, v, times = (trace[k] for k in ("states","actions","decision_ms"))
    assert states.shape == (n+1,3) and v.shape == trace["applied"].shape == (n,2)
    assert np.isfinite(states).all() and np.isfinite(v).all() and np.isfinite(times).all()
    np.testing.assert_allclose(states[0],scene.start)
    np.testing.assert_allclose(v,trace["applied"],rtol=0,atol=1e-8)
    assert np.all(v[:,0] >= -1e-9) and np.all(v[:,0] <= 1+1e-9)
    assert np.all(abs(v[:,1]) <= 1.5+1e-9)
    assert np.all(abs(np.diff(np.vstack([[0.,0.],v]),axis=0)) <= np.array([.15,.30])+1e-8)
    xy, theta = states[:,:2], states[:,2]
    expected = .1*v[:,:1]*np.column_stack([np.cos(theta[:-1]),np.sin(theta[:-1])])
    np.testing.assert_allclose(np.diff(xy,axis=0),expected,rtol=0,atol=1e-9)
    assert np.all(abs((np.diff(theta)-.1*v[:,1]+np.pi)%(2*np.pi)-np.pi)<1e-9)
    assert abs(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()-float(r["path_length_m"]))<1e-8
    assert abs(n*.1-float(r["sim_time_s"]))<1e-8
    assert len(times) in (n,n+1) and (times>=0).all()
    assert abs(float(r["decision_mean_ms"])-(times.mean() if len(times) else 0.)) < 1e-8
    assert abs(float(r["decision_max_ms"])-times.max(initial=0.)) < 1e-8
    boxes = [box(x-w/2,y-h/2,x+w/2,y+h/2) for x,y,w,h in scene.rectangles]
    gap = static_gap(xy,boxes)
    if movers:
        obs = trace["moving_obstacles"]
        assert obs.shape == (n+1,len(movers),5)
        dynamic = []
        for j, spec in enumerate(movers):
            pos = obs[:,j,:2]
            np.testing.assert_allclose(pos[0],spec.position)
            np.testing.assert_allclose(obs[:,j,4],spec.radius)
            velocity = np.array(spec.velocity)
            inside = ((pos+.1*velocity >= spec.radius) & (pos+.1*velocity <= 20-spec.radius)).all(axis=1)
            if hasattr(spec, "stop_step"):
                indices = np.arange(len(pos))
                paused = indices >= spec.stop_step
                if spec.restart_step is not None:
                    paused &= indices < spec.restart_step
                inside &= ~paused
            np.testing.assert_allclose(obs[:,j,2:4],inside[:,None]*velocity)
            np.testing.assert_allclose(np.diff(pos,axis=0),.1*obs[:-1,j,2:4],atol=1e-8)
            relative = xy-pos
            dynamic.append(geometry(relative).distance(Point(0.,0.))-(.2+spec.radius))
            if n:
                assert geometry(relative[:-1]).distance(Point(0.,0.)) >= .2+spec.radius-1e-9
        assert abs(min(dynamic)-float(r["min_dynamic_clearance_m"]))<1e-8
        gap = min(gap,min(dynamic))
    else:
        assert "moving_obstacles" not in trace
    assert abs(gap-float(r["min_clearance_m"]))<.0050001
    goal = np.linalg.norm(xy-scene.goal[:2],axis=1)
    assert abs(goal[-1]-float(r["goal_distance_m"]))<1e-8
    assert (goal[:-1]>=.3).all()
    reason = r["failure_reason"]
    assert bool(int(r["success"])) == (not reason)
    assert bool(int(r["collision"])) == (reason=="collision")
    if reason=="collision":
        assert gap <= 1e-8
    else:
        assert gap > 0
    if not reason:
        assert goal[-1]<.3
    elif reason=="planning_failure":
        assert n==0 and not len(trace["global_path"])
    elif reason in ("timeout","timeout_stalled"):
        assert n==1200 and goal[-1]>=.3
        stalled = np.linalg.norm(xy[-100:]-xy[-1],axis=1).max()<.3
        assert stalled == (reason=="timeout_stalled")
    elif reason=="decision_budget":
        assert times[-1]>1000
    elif reason=="planning_budget":
        assert float(r["global_planning_ms"])>5000
    else:
        assert reason=="collision"
    path = trace["global_path"]
    if len(path):
        np.testing.assert_allclose(path[[0,-1]],[scene.start[:2],scene.goal[:2]])
        margin = json.loads(r["parameters_json"]).get("path_margin",0.)
        assert static_gap(path,boxes) >= margin-1e-8
    else:
        assert r["method"]=="dwa" or reason=="planning_failure"
    return path


def check(folder, archive=None):
    if not __debug__:
        raise RuntimeError("Run without -O")
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    assert manifest["source_sha256_lf"] == sources(), "Use the experiment's original source revision"
    grid, rows = records(folder/"planning.csv"),records(folder/"episodes.csv")
    check_grid(grid)
    assert len(rows)==manifest["episodes"]==len(set(r["trace_file"] for r in rows))
    paths = {}
    for task,r in zip(schedule(),rows,strict=True):
        suite,scene,movers,seed,variant,method,p = task
        assert (suite,scene.kind,scene.seed,variant,method) == (
            r["suite"],r["scene"],int(r["seed"]),r["variant"],r["method"])
        assert r["algorithm_seed"] in ("",str(seed)) and p.dict()==json.loads(r["parameters_json"])
        expected_scene = dict(scene=asdict(scene),movers=[asdict(m) for m in movers])
        assert json.loads(json.dumps(expected_scene))==manifest["scenes"][scene.name]
        tag = "w0.4" if method in ("dwa","astar_dwa") else f"s{seed}"
        assert r["trace_id"]==f"{scene.name}__{method}__{tag}"
        key = f"traces/{suite}/{variant}/{r['trace_id']}.npz"
        assert r["trace_file"]==key
        file = BytesIO(archive.read(key)) if archive else folder/key
        with np.load(file) as trace:
            path = check_episode(r,scene,movers,trace)
        if (suite=="static" and variant in ("original","fast","speed","fusion")) or movers:
            np.testing.assert_array_equal(paths.setdefault(scene.name,path),path)
    print(f"PASS {len(grid)} planning records and {len(rows)} complete simulator traces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--pack", action="store_true",help="Verify raw traces, then archive only NPZ files")
    args = parser.parse_args()
    folder = args.directory
    zip_path = folder/"traces.zip"
    if args.pack or not zip_path.exists():
        check(folder)
    if args.pack:
        with ZipFile(zip_path,"x") as archive:
            for r in records(folder/"episodes.csv"):
                archive.write(folder/r["trace_file"],r["trace_file"])
    if zip_path.exists():
        with ZipFile(zip_path) as archive:
            check(folder,archive)


if __name__ == "__main__":
    main()
