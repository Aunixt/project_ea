"""IR-SIM integration, paired evaluation, raw per-episode and per-step records."""
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from time import sleep
import csv
import hashlib
import importlib.metadata
from inspect import signature
import json
import os
import platform
import subprocess
import sys

import irsim
import numpy as np

from ..environment.worlds import ROOT, DT, Scene, astar, generate, save_scene, clearance
from ..environment.obstacles import DYNAMIC_KINDS, DYNAMIC_SEEDS, initial_obstacles, observe
from ..environment.collision import moving_clearance
from ..environment.doorways import DOOR_KINDS, DOOR_SEEDS
from ..methods import METHODS, PlanningFailure, load_method

BASELINE_METHODS = ("dwa", "astar_dwa")
KINDS = ("random", "u_shape", "narrow")
SEEDS = list(range(1000,1010))
WEIGHTS = (0.1,0.4,1.0)


@dataclass(frozen=True)
class SharedRoute:
    path: np.ndarray | None
    planning_ms: float


def run(scene, method, parameters, output, display=False, algorithm_seed=None, *, movers=None,
        show_path=False, speed=1, shared_route=None):
    if display:
        # Let Matplotlib choose an installed GUI first. A shell or earlier
        # headless run may have explicitly selected the non-interactive Agg.
        import matplotlib.pyplot as plt
        if plt.get_backend().lower() == "agg":
            try:
                plt.switch_backend("TkAgg")
            except ImportError as exc:
                raise RuntimeError(
                    "--show requires a GUI backend. Enable Tk or Qt, or run without --show."
                ) from exc
    plugin = load_method(method)
    if parameters is None:
        parameters = plugin.Parameters()
    if not isinstance(parameters, plugin.Parameters):
        raise TypeError(f"{method} requires {plugin.Parameters.__name__}")
    seed = scene.seed if algorithm_seed is None else algorithm_seed
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    specs = initial_obstacles(scene.kind, scene.seed) if movers is None else tuple(movers)
    scene_file = save_scene(scene,output/"scenes", movers=specs)
    init_start = perf_counter()
    planning_failure = False
    path = None
    try:
        if shared_route is None:
            planner, path = plugin.build(scene, parameters, seed)
        elif shared_route.path is None:
            raise PlanningFailure("The shared RRT-Connect search failed")
        else:
            planner, path = plugin.build(scene, parameters, seed, shared_path=shared_route.path)
    except PlanningFailure:
        planning_failure = True
        planner = None
    planning_ms = (perf_counter()-init_start)*1000
    if shared_route is not None:
        planning_ms += shared_route.planning_ms
    backend_setup_ms = None
    if hasattr(planner, "prepare_backend"):
        setup_start = perf_counter()
        planner.prepare_backend()
        backend_setup_ms = (perf_counter() - setup_start) * 1000
    env = irsim.make(str(scene_file),display=display,headless=not display,log_level="ERROR",seed=scene.seed)
    robot = env.robot
    objects = env.obstacle_list[len(scene.rectangles):]
    observation = observe(objects, specs, 0, DT)
    history = [observation] if specs else []
    # Resolve the old two-argument contract once, outside decision timing.
    accepts_observation = planner is not None and "observation" in signature(planner.decide).parameters
    states = [robot.state[:3,0].copy()]
    commands, times, applied = [], [], []
    reason = "timeout"
    start_wall = perf_counter()
    min_clearance = float(clearance(states[0][:2],scene.rectangles))
    min_dynamic = moving_clearance(states[0], states[0], observation, observation)
    min_clearance = min(min_clearance, min_dynamic)
    try:
        if min_dynamic <= 0:
            reason = "collision"
        elif planning_failure:
            reason = "planning_failure"
        elif planning_ms > 5000:
            reason = "planning_budget"
        elif np.linalg.norm(states[0][:2]-scene.goal[:2]) < 0.3 and min_clearance > 0:
            reason = "success"
        else:
            for step in range(1200):
                kwargs = {"observation": observation} if accepts_observation else {}
                tick = perf_counter()
                action = np.asarray(planner.decide(states[-1].copy(), robot.velocity[:2,0].copy(),
                                                   **kwargs), dtype=float)
                elapsed = (perf_counter()-tick)*1000
                if action.shape != (2,) or not np.isfinite(action).all():
                    raise ValueError(f"{method}.decide must return two finite values [v, omega]")
                times.append(elapsed)
                if elapsed > 1000:  # same generous per-decision budget for every method
                    reason = "decision_budget"
                    break
                commands.append(action.copy())
                if specs:
                    velocities = [list(o.velocity) for o in observation.obstacles]
                    env.step([action.tolist(), *velocities], action_id=[robot.id, *(o.id for o in objects)])
                else:
                    env.step(action.reshape(2,1))
                current = robot.state[:3,0].copy()
                applied.append(np.asarray(robot.velocity[:2,0]).copy())
                segment = np.linspace(states[-1][:2],current[:2],11)
                segment_clearance = float(np.min(clearance(segment,scene.rectangles)))
                if specs:
                    next_obs = observe(objects, specs, step+1, DT)
                    gap = moving_clearance(states[-1], current, observation, next_obs)
                    min_dynamic = min(min_dynamic, gap)
                    segment_clearance = min(segment_clearance, gap)
                    observation = next_obs
                    history.append(observation)
                min_clearance = min(min_clearance,segment_clearance)
                states.append(current)
                if display and (step % speed == 0 or step == 1199 or robot.collision_flag
                                or segment_clearance <= 0 or np.linalg.norm(current[:2]-scene.goal[:2]) < .3):
                    if show_path and (path is not None or hasattr(planner, "path")):
                        guide = getattr(planner, "path", path)
                        if guide is not None and len(guide) >= 2:
                            env.draw_trajectory(np.asarray(guide).T, "b--", refresh=True)
                    env.render(0.001)
                if robot.collision_flag or segment_clearance <= 0:
                    reason = "collision"
                    break
                if np.linalg.norm(current[:2]-scene.goal[:2]) < 0.3:
                    reason = "success"
                    break
            if reason == "timeout" and len(states) > 101:
                if np.max(np.linalg.norm(np.asarray(states[-100:])[:,:2]-states[-1][:2],axis=1)) < 0.3:
                    reason = "timeout_stalled"
    finally:
        if display:
            # IR-SIM calls plt.pause in display mode. Zero waits indefinitely.
            env.end(1.0)
    states = np.asarray(states)
    tag = plugin.trace_tag(parameters, seed) if hasattr(plugin, "trace_tag") else f"s{seed}"
    trace_id = f"{scene.name}__{method}__{tag}"
    extra = {}
    if specs:
        extra["moving_obstacles"] = np.asarray([
            [[*o.position, *o.velocity, o.radius] for o in obs.obstacles] for obs in history
        ])
    if hasattr(planner, "navigation_trace"):
        extra.update(planner.navigation_trace())
    np.savez_compressed(output/f"{trace_id}.npz",states=states, **extra,
                        actions=np.asarray(commands).reshape(-1,2),
                        applied=np.asarray(applied).reshape(-1,2),
                        decision_ms=np.asarray(times),
                        global_path=path if path is not None else np.empty((0,2)))
    length = float(np.linalg.norm(np.diff(states[:,:2],axis=0),axis=1).sum())
    row = {
        "trace_id":trace_id,"method":method,"scene":scene.kind,"seed":scene.seed,
        "obstacle_weight":getattr(parameters,"obstacle_weight",""),"success":int(reason=="success"),
        "failure_reason":"" if reason=="success" else reason,"collision":int(reason=="collision"),
        "steps":len(states)-1,"sim_time_s":round((len(states)-1)*DT,6),
        "path_length_m":length,"goal_distance_m":float(np.linalg.norm(states[-1,:2]-scene.goal[:2])),
        "min_clearance_m":min_clearance,"decision_mean_ms":float(np.mean(times)) if times else 0.,
        "decision_std_ms":float(np.std(times,ddof=1)) if len(times)>1 else 0.,
        "decision_max_ms":max(times,default=0.),"global_planning_ms":planning_ms,
        "episode_wall_s":perf_counter()-start_wall,"no_safe_steps":getattr(planner,"no_safe_steps",0),
        "parameters_json":json.dumps(parameters.dict(),sort_keys=True),
    }
    if specs:
        row["min_dynamic_clearance_m"] = min_dynamic
    if hasattr(planner, "navigation_metrics"):
        row.update(planner.navigation_metrics())
    if backend_setup_ms is not None:
        row["backend_setup_ms"] = backend_setup_ms
    if shared_route is not None:
        row["shared_rrt_planning_ms"] = shared_route.planning_ms
    if method not in BASELINE_METHODS:
        row["algorithm_seed"] = seed
    return row


def write_csv(rows,path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8-sig") as f:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(f,fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    # Windows readers/antivirus can briefly hold the destination open. Keep the
    # atomic replacement and retry transient sharing failures without losing rows.
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05*(attempt+1))


def provenance():
    packages = {p:importlib.metadata.version(p) for p in
                ("ir-sim","numpy","matplotlib","scipy","shapely","pyyaml","pillow","pymupdf","pypdf")}
    data = {"timestamp_local":datetime.now().astimezone().isoformat(),
            "user_date":"2026-11-25","timezone":"Asia/Shanghai",
            "python":sys.version,"executable":sys.executable,"os":platform.platform(),
            "machine":platform.machine(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),
            "packages":packages,"test_seeds":SEEDS,"pilot_seeds":[11,12,13],
            "dt":DT,"max_steps":1200,"decision_budget_ms":1000,"planning_budget_ms":5000,
            "code_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted((ROOT/"navlab").rglob("*.py"))}}
    folder = ROOT/"results"
    folder.mkdir(exist_ok=True)
    (folder/"environment.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    frozen = subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True)
    (ROOT/"requirements-lock.txt").write_text(frozen,encoding="utf-8")


def pilot():
    rows=[]
    for seed,kind in zip((11,12,13),KINDS):
        scene = generate(kind,seed)
        for method in BASELINE_METHODS:
            row=run(scene,method,None,ROOT/"results"/"pilot"/"traces")
            rows.append(row)
            write_csv(rows,ROOT/"results"/"pilot"/"episodes.csv")
            print(f"PILOT {scene.name} {method}: {row['success']} {row['failure_reason']} "
                  f"t={row['sim_time_s']:.1f}s d={row['goal_distance_m']:.2f}m "
                  f"decision={row['decision_mean_ms']:.2f}ms",flush=True)
    provenance()


def evaluate():
    from ..methods.dwa import Parameters
    destination = ROOT/"results"/"episodes.csv"
    if destination.exists():
        raise FileExistsError("results/episodes.csv already exists; use a fresh output archive before rerunning")
    # Freeze before seeing final test outcomes. The manifest includes every tested map.
    manifest=[]
    scenes=[]
    for kind in KINDS:
        for seed in SEEDS:
            scene=generate(kind,seed)
            validation_path=astar(scene)
            save_scene(scene,ROOT/"scenes")
            manifest.append({**asdict(scene),"feasible_grid_path_length_m":
                             float(np.linalg.norm(np.diff(validation_path,axis=0),axis=1).sum())})
            scenes.append(scene)
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/"test_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (ROOT/"results"/"frozen_parameters.json").write_text(json.dumps(Parameters().dict(),indent=2),encoding="utf-8")
    provenance()
    rows=[]
    tasks = [(scene,weight,method) for i,scene in enumerate(scenes)
             for weight in (WEIGHTS if scene.kind=="narrow" else (0.4,))
             for method in (BASELINE_METHODS if i%2==0 else BASELINE_METHODS[::-1])]
    # Alternate order to avoid systematically assigning all cold/early runs to one method.
    for index,(scene,weight,method) in enumerate(tasks):
        row=run(scene,method,Parameters(obstacle_weight=weight),ROOT/"results"/"traces")
        rows.append(row)
        write_csv(rows,destination)
        print(f"[{index+1}/{len(tasks)}] {row['trace_id']}: {row['success']} "
              f"{row['failure_reason']} t={row['sim_time_s']:.1f}s "
              f"decision={row['decision_mean_ms']:.2f}ms",flush=True)
    print("All episodes saved, including failures.",flush=True)


def demo(kind="u_shape",seed=1000,method="astar_dwa",display=False,algorithm_seed=None,
         *, parameters=None, show_path=False, speed=1, output=None):
    destination = Path(output) if output else ROOT/"results"/"demo"
    if output:
        destination.mkdir(exist_ok=False, parents=True)
    row=run(generate(kind,seed),method,parameters,destination,display,algorithm_seed,
            show_path=show_path, speed=speed)
    if output:
        write_csv([row],destination/"episodes.csv")
    print(json.dumps(row,ensure_ascii=False,indent=2))


def compare(methods, output, algorithm_seed=None, suite="static", *, parameters=None):
    """Run the same scenarios for everyone without touching the original report."""
    if suite == "static":
        kinds, seeds = KINDS, SEEDS
    elif suite == "dynamic":
        kinds, seeds = DYNAMIC_KINDS, DYNAMIC_SEEDS
    elif suite == "doors":
        kinds, seeds = DOOR_KINDS, DOOR_SEEDS
    else:
        raise ValueError(f"Unknown suite: {suite}")
    if len(methods) < 2 or len(set(methods)) != len(methods):
        raise ValueError("Choose at least two distinct methods")
    for method in methods:
        load_method(method)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in kinds:
        for index, seed in enumerate(seeds):
            # Rotate the starting method to distribute cold starts.
            first = index % len(methods)
            for method in methods[first:] + methods[:first]:
                row = run(generate(kind,seed), method, (parameters or {}).get(method), destination/"traces",
                          algorithm_seed=algorithm_seed)
                rows.append(row)
                write_csv(rows, destination/"episodes.csv")
                print(f"[{len(rows)}] {row['trace_id']} {row['failure_reason'] or 'success'}",
                      flush=True)
