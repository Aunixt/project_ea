"""Isolated, reproducible RRT experiment and independent trace validation."""
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from shapely.geometry import LineString, Point, box

from ..methods.rrt_connect.parameters import RRTParameters
from .runner import KINDS, SEEDS, run, write_csv
from ..environment.worlds import ROOT, DT, Scene, generate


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


def summarize(rows):
    result = {}
    for kind in (*KINDS, "all"):
        group = [r for r in rows if kind == "all" or r["scene"] == kind]
        successful = [r for r in group if int(r["success"])]
        result[kind] = {
            "episodes": len(group), "successes": len(successful),
            "collisions": sum(int(r["collision"]) for r in group),
            "failures": dict(Counter(r["failure_reason"] for r in group if r["failure_reason"])),
            "mean_success_path_m": float(np.mean([r["path_length_m"] for r in successful])) if successful else None,
            "mean_success_time_s": float(np.mean([r["sim_time_s"] for r in successful])) if successful else None,
            "std_success_path_m": float(np.std([r["path_length_m"] for r in successful], ddof=1)) if len(successful)>1 else None,
            "std_success_time_s": float(np.std([r["sim_time_s"] for r in successful], ddof=1)) if len(successful)>1 else None,
            "min_clearance_m": min(float(r["min_clearance_m"]) for r in group),
            "mean_episode_decision_ms": float(np.mean([r["decision_mean_ms"] for r in group])),
            "max_decision_ms": max(float(r["decision_max_ms"]) for r in group),
            "mean_initial_planning_ms": float(np.mean([r["global_planning_ms"] for r in group])),
            "max_initial_planning_ms": max(float(r["global_planning_ms"]) for r in group),
            "map_successes": {str(seed): sum(int(r["success"]) for r in group if int(r["seed"]) == seed)
                              for seed in SEEDS} if kind != "all" else None,
        }
    return result


def plot_examples(destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    for ax, kind in zip(axes, KINDS):
        scene = generate(kind, 1000)
        for x, y, w, h in scene.rectangles:
            ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, color="0.25"))
        with np.load(destination/"traces"/f"{scene.name}__rrt_connect__s0.npz") as trace:
            path, states = trace["global_path"], trace["states"]
        if len(path):
            ax.plot(path[:, 0], path[:, 1], "--", color="#cc7a00", label="Planned path")
        ax.plot(states[:, 0], states[:, 1], color="#147d92", label="Robot center")
        ax.scatter(*scene.start[:2], c="#247a36", marker="o", label="Start")
        ax.add_patch(Circle(scene.goal[:2], 0.3, color="#a52f4c", alpha=0.4, label="Goal region"))
        ax.set(xlim=(0, 20), ylim=(0, 20), aspect="equal", title=f"{kind}, map seed 1000, RNG 0",
               xlabel="x (m)", ylabel="y (m)")
        ax.grid(alpha=0.15)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.savefig(destination/"trajectories.png", dpi=170)
    plt.close(fig)


def evaluate_third(output=None, repetitions=3):
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    destination = Path(output) if output else ROOT/"results"/f"rrt_connect_{stamp}"
    # A whole run owns a fresh directory; partial runs and old baselines survive.
    destination.mkdir(parents=True, exist_ok=False)
    p = RRTParameters()
    scenes = [generate(kind, seed) for kind in KINDS for seed in SEEDS]
    metadata = {
        "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "method": "rrt_connect", "parameters": p.dict(),
        "scene_seeds": SEEDS, "algorithm_seeds": list(range(repetitions)),
        "unit": "30 maps, repeated with independent planner RNG seeds; repetitions are not new maps",
        "python": sys.version, "platform": platform.platform(),
        "command": sys.argv, "decision_budget_ms": 1000, "initialization_budget_ms": 5000,
        "source_sha256": {file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                          for file in [ROOT/"run.py", *sorted((ROOT/"navlab").rglob("*.py"))]},
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("ir-sim", "numpy", "shapely", "matplotlib")},
        "source_state": "Workspace snapshot identified by SHA256; no clean-commit claim",
    }
    (destination/"manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for filename in metadata["source_sha256"]:
        snapshot = destination/"source"/filename
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT/filename).read_bytes())
    (destination/"scenes.json").write_text(json.dumps([dict(kind=s.kind, seed=s.seed, start=s.start,
        goal=s.goal, rectangles=s.rectangles) for s in scenes], indent=2), encoding="utf-8")
    rows = []
    for scene in scenes:
        for algorithm_seed in range(repetitions):
            row = run(scene, "rrt_connect", p, destination/"traces", algorithm_seed=algorithm_seed)
            rows.append(row)
            write_csv(rows, destination/"episodes.csv")
            verify_trace(scene, row, destination/"traces"/(row["trace_id"]+".npz"))
            print(f"[{len(rows)}/{len(scenes)*repetitions}] {row['trace_id']}: "
                  f"{'success' if row['success'] else row['failure_reason']} "
                  f"t={row['sim_time_s']:.1f}s min_clearance={row['min_clearance_m']:.3f}m", flush=True)
    summary = summarize(rows)
    (destination/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    verification = {"passed": True, "episodes_checked": len(rows),
                    "checks": ["independent Shapely swept trajectory and global path clearance",
                               "speed and acceleration bounds; applied commands; Euler position and angle integration",
                               "trace/CSV shape, outcome, path length, goal distance, simulation time and decision timing"]}
    (destination/"verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    plot_examples(destination)
    print(json.dumps({"output": str(destination), "summary": summary}, indent=2), flush=True)


def verify_saved(output):
    if output is None:
        raise ValueError("verify-third requires --output pointing to an existing run directory")
    destination = Path(output)
    manifest = json.loads((destination/"manifest.json").read_text(encoding="utf-8"))
    scenes = {(s["kind"], s["seed"]): Scene(**s) for s in
              json.loads((destination/"scenes.json").read_text(encoding="utf-8"))}
    with (destination/"episodes.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    expected = {(kind, seed, rng) for kind in KINDS for seed in manifest["scene_seeds"]
                for rng in manifest["algorithm_seeds"]}
    actual = {(r["scene"], int(r["seed"]), int(r["algorithm_seed"])) for r in rows}
    assert actual == expected and len(rows) == len(expected)
    assert len({r["trace_id"] for r in rows}) == len(rows)
    for row in rows:
        assert json.loads(row["parameters_json"]) == manifest["parameters"]
        verify_trace(scenes[(row["scene"], int(row["seed"]))], row,
                     destination/"traces"/(row["trace_id"]+".npz"))
    for filename, digest in manifest["source_sha256"].items():
        # Older manifests stored Windows path separators, even for portable snapshots.
        snapshot = destination/"source"/filename.replace("\\", "/")
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest
    print(f"PASS {len(rows)} saved episodes: complete map/RNG coverage, source snapshots, "
          "independent swept collision geometry, action bounds, integration and metrics")
