"""Checks use independent geometry and recompute metrics from actual traces."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from shapely.geometry import Point, box, LineString

from .worlds import ROOT, Scene, clearance, astar, generate, save_scene, DT
from .planners import DWA, Parameters, path_cost, path_distance, wrap


def check_dwa():
    """Focused regression cases for braking, emergency fallback and route scoring."""
    state = np.array([5., 5., 0.])
    wall = Scene("wall", 1, state.tolist(), [10., 5., 0.], [[5.7, 5., .2, 3.]])
    planner = DWA(wall, Parameters())
    np.testing.assert_array_equal(
        planner._braking_safe(state, np.array([[1., 0.], [.4, 0.]])), [False, True]
    )
    np.testing.assert_allclose(planner.decide(state, np.array([1., .6])), [.85, .3])
    assert planner.no_safe_steps == 1

    corner = Scene("corner", 1, wall.start, wall.goal, [[5.4, 5.39, .12, .12]])
    moves = np.array([[1., 0.], [1., 1.5], [1., -1.5]])
    np.testing.assert_array_equal(DWA(corner, Parameters())._braking_safe(state, moves),
                                  [True, False, True])
    path = np.array([[5., 5.], [7., 5.], [7., 5.], [7., 8.]])
    points = np.array([[6., 5.2], [7.3, 6.], [7., 9.]])
    np.testing.assert_allclose(path_distance(points, path), [.2, .3, 1.])
    np.testing.assert_allclose(path_distance(points, path[-1:]), np.linalg.norm(points - path[-1], axis=1))
    baseline = DWA(corner, Parameters(), path)
    weighted = DWA(corner, Parameters(path_weight=.05), path)
    args = (points[:, None, :], np.zeros((3, 1)), np.ones(3), np.ones(3), path[-1])
    np.testing.assert_allclose(baseline._score(*args) - weighted._score(*args), [.01, .015, .05])
    trajectories = np.array([[[6., 6.], [6., 5.]], [[5., 5.], [5., 7.]]])
    for mode, expected in (("end", [0., 2.]), ("mean", [.5, 1.]), ("max", [1., 2.])):
        np.testing.assert_allclose(path_cost(trajectories, path, mode), expected)
        args = (trajectories, np.zeros((2, 2)), np.ones(2), np.ones(2), path[-1])
        scored = DWA(corner, Parameters(path_weight=.05, path_cost_mode=mode), path)
        np.testing.assert_allclose(baseline._score(*args) - scored._score(*args), .05*np.array(expected))
    for seconds in (.5, 1., 2., 3., 5.):
        test = DWA(wall, Parameters(horizon=seconds))
        predicted, _ = test._predict(state, moves)
        assert predicted.shape == (3, round(seconds/DT), 2)
        np.testing.assert_allclose(predicted[0, -1], [5 + seconds, 5])
    # At 1 m/s the first 0.1 s is clear,
    # yet a complete emergency stop still needs more space than available.
    short = DWA(wall, Parameters(horizon=.1))
    assert not short._braking_safe(state, moves[:1])[0]
    short.decide(state, np.array([1., 0.]))
    total, clear, safe = short.candidate_counts
    assert total == clear > safe
    for invalid in (dict(horizon=0.), dict(horizon=.15), dict(horizon=np.inf),
                    dict(path_cost_mode="unknown")):
        with np.testing.assert_raises(ValueError):
            Parameters(**invalid)
    with np.testing.assert_raises(ValueError):
        DWA(wall, Parameters(path_weight=.05))
    for mode in ("end","mean","max"):
        unweighted = DWA(corner, Parameters(path_cost_mode=mode), path)
        np.testing.assert_allclose(unweighted._score(*args), baseline._score(*args))


def verify():
    import irsim
    checks=[]
    check_dwa()
    checks.append("DWA straight and turning stops, fallback and path deviation scoring")
    rectangles=[[7.,8.,2.,4.],[12.,13.,1.5,0.8]]
    rng=np.random.default_rng(2701)
    for point in rng.uniform(0.3,19.7,(200,2)):
        shapes=[box(x-w/2,y-h/2,x+w/2,y+h/2) for x,y,w,h in rectangles]
        expected=min([Point(point).distance(shape)-0.2 for shape in shapes]+
                     [min(*point,*(20-point))-0.2])
        assert abs(float(clearance(point,rectangles))-expected)<1e-10
    checks.append("200 independent Shapely point/rectangle distance checks")
    for kind in ("random","u_shape","narrow"):
        for seed in range(1000,1010):
            scene=generate(kind,seed)
            path=astar(scene)
            line=LineString(path)
            for x,y,w,h in scene.rectangles:
                assert line.distance(box(x-w/2,y-h/2,x+w/2,y+h/2))>0.2
    checks.append("30 test maps: independent continuous path clearance > robot radius")
    scratch=ROOT/"tmp"/"verification"
    scene=Scene("integration_check",1,[2.,2.,0.],[18.,18.,0.],rectangles)
    env=irsim.make(str(save_scene(scene,scratch)),headless=True,log_level="ERROR")
    # Check that IR-SIM's actual rectangle orientation and dimensions match planner geometry.
    for obstacle,rect in zip(env.obstacle_list,rectangles):
        x,y,w,h=rect
        assert np.allclose(obstacle.geometry.bounds,[x-w/2,y-h/2,x+w/2,y+h/2])
    for action in ([0.1,0.2],[0.2,0.4],[0.3,0.6],[0.15,0.3]):
        before=env.robot.state[:,0].copy()
        expected=before+DT*np.array([action[0]*np.cos(before[2]),action[0]*np.sin(before[2]),action[1]])
        expected[2]=wrap(expected[2])
        env.step(np.asarray(action).reshape(2,1))
        assert np.allclose(env.robot.state[:,0],expected,atol=1e-10)
    checks.append("IR-SIM geometry alignment and differential-drive integration")
    collision_scene=Scene("collision_check",1,[2.,2.,0.],[18.,2.,0.],[[3.,2.,0.4,2.]])
    env2=irsim.make(str(save_scene(collision_scene,scratch)),headless=True,log_level="ERROR")
    for _ in range(30):
        env2.step(np.array([[0.5],[0.]]))
        if env2.robot.collision_flag:
            break
    assert env2.robot.collision_flag,"Platform collision detector was not triggered"
    checks.append("Deliberate wall impact triggers IR-SIM collision flag")
    csv_file=ROOT/"results"/"episodes.csv"
    if csv_file.exists():
        with csv_file.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==100,len(rows)
        assert len({r["trace_id"] for r in rows})==100
        main=[r for r in rows if float(r["obstacle_weight"])==0.4]
        assert len(main)==60
        for kind in ("random","u_shape","narrow"):
            for method in ("dwa","astar_dwa"):
                assert {int(r["seed"]) for r in main if r["scene"]==kind and r["method"]==method}==set(range(1000,1010))
        for row in rows:
            trace=np.load(ROOT/"results"/"traces"/(row["trace_id"]+".npz"))
            state,commands,applied=trace["states"],trace["actions"],trace["applied"]
            assert len(state)-1==int(row["steps"])==len(commands)==len(applied)
            assert len(state)-1<=1200
            assert np.isfinite(state).all() and np.isfinite(commands).all()
            assert ((commands[:,0]>=-1e-8)&(commands[:,0]<=1+1e-8)).all()
            assert (np.abs(commands[:,1])<=1.5+1e-8).all()
            deltas=np.diff(np.vstack([np.zeros(2),commands]),axis=0)
            assert (np.abs(deltas)<=np.array([0.15,0.3])+1e-7).all()
            assert np.allclose(commands,applied,atol=1e-7)
            expected_delta=DT*np.column_stack([applied[:,0]*np.cos(state[:-1,2]),
                                               applied[:,0]*np.sin(state[:-1,2])])
            assert np.allclose(np.diff(state[:,:2],axis=0),expected_delta,atol=1e-9)
            length=np.linalg.norm(np.diff(state[:,:2],axis=0),axis=1).sum()
            assert abs(length-float(row["path_length_m"]))<1e-8
            assert abs(DT*(len(state)-1)-float(row["sim_time_s"]))<1e-8
            assert abs(trace["decision_ms"].mean()-float(row["decision_mean_ms"]))<1e-8
            scene=generate(row["scene"],int(row["seed"]))
            distance=np.linalg.norm(state[-1,:2]-scene.goal[:2])
            assert (int(row["success"])==1)==(distance<0.3 and int(row["collision"])==0)
            if not int(row["collision"]):
                for x,y,w,h in scene.rectangles:
                    assert LineString(state[:,:2]).distance(box(x-w/2,y-h/2,x+w/2,y+h/2))>0.2-1e-8
        checks.append("100 trace/CSV consistency checks: paired seeds, actions, accelerations, simulator motion, outcomes and metrics")
    report={"passed":True,"checks":checks}
    target=ROOT/"results"/"verification.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    for check in checks:
        print("PASS",check)
