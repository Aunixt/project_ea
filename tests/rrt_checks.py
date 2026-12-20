"""Independent RRT path and simulator checks for the test suite."""
import json
import math

import numpy as np
from shapely.geometry import LineString, Point, box

from navlab.environment.worlds import DT, Scene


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


def check_path(scene, path, margin):
    np.testing.assert_allclose(path[[0,-1]], [scene.start[:2],scene.goal[:2]])
    line = LineString(path)
    gaps = [line.distance(box(x-w/2, y-h/2, x+w/2, y+h/2))
            for x, y, w, h in scene.rectangles]
    gap = min(*gaps, float(np.min(np.minimum(path,20-path)))) - .2
    if gap < margin-1e-9:
        raise AssertionError(f"Unsafe planned route in {scene.name}")
    return line.length, gap


def verify_trace(scene, row, filename):
    """Use Shapely swept geometry and recorded simulator motion, not planner safety."""
    with np.load(filename) as trace:
        states, actions, applied = (trace[key] for key in ("states", "actions", "applied"))
        path, times = trace["global_path"], trace["decision_ms"]
    steps = int(row["steps"])
    assert states.shape == (steps+1, 3)
    assert actions.shape == applied.shape == (steps, 2)
    assert np.isfinite(states).all() and np.isfinite(actions).all() and np.isfinite(times).all()
    assert np.allclose(states[0], scene.start)
    assert np.allclose(actions, applied, atol=1e-8)
    assert np.all((actions[:, 0] >= -1e-9) & (actions[:, 0] <= 1+1e-9))
    assert np.all(np.abs(actions[:, 1]) <= 1.5+1e-9)
    changes = np.diff(np.vstack([np.zeros(2), actions]), axis=0)
    assert np.all(np.abs(changes) <= np.array([0.15, 0.3])+1e-8)
    expected = DT*applied[:, :1]*np.column_stack([np.cos(states[:-1, 2]), np.sin(states[:-1, 2])])
    assert np.allclose(np.diff(states[:, :2], axis=0), expected, atol=1e-9)
    angle_errors = (np.diff(states[:, 2])-DT*applied[:, 1]+np.pi)%(2*np.pi)-np.pi
    assert np.max(np.abs(angle_errors), initial=0.) < 1e-9
    geometry = LineString(states[:, :2]) if steps else Point(states[0, :2])
    obstacles = [box(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in scene.rectangles]
    measured_clearance = min([geometry.distance(o)-0.2 for o in obstacles]+
                             [float(np.min(np.minimum(states[:, :2], 20-states[:, :2])))-0.2])
    assert abs(measured_clearance-float(row["min_clearance_m"])) < 0.005+1e-8
    if not int(row["collision"]):
        assert measured_clearance > 0
    length = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()
    distance = np.linalg.norm(states[-1, :2]-scene.goal[:2])
    assert abs(length-float(row["path_length_m"])) < 1e-8
    assert abs(distance-float(row["goal_distance_m"])) < 1e-8
    assert abs(steps*DT-float(row["sim_time_s"])) < 1e-8
    assert (row["failure_reason"] == "") == bool(int(row["success"]))
    if int(row["success"]):
        assert distance < 0.3 and not int(row["collision"])
    if len(path):
        assert np.allclose(path[0], scene.start[:2]) and np.allclose(path[-1], scene.goal[:2])
        path_geometry = LineString(path) if len(path) > 1 else Point(path[0])
        p = json.loads(row["parameters_json"])
        assert all(path_geometry.distance(o)-0.2 > p["path_margin"]-1e-8 for o in obstacles)
        assert np.min(np.minimum(path, 20-path))-0.2 > p["path_margin"]-1e-8
    assert len(times) in (steps, steps+1)
    if len(times):
        assert abs(times.mean()-float(row["decision_mean_ms"])) < 1e-8
    return measured_clearance
