"""Interleaved static IR-SIM trials for scan-only planning and control."""
import argparse
import hashlib
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import platform
import subprocess

import numpy as np

from navlab.environment.worlds import ROOT
from navlab.evaluation.runner import run, write_csv
from navlab.methods.lidar_cross import Parameters
from .frontier_scenes import fixture, FORKS, STRESS

CROSS = ("astar_dwa", "rrt_dwa", "astar_mppi", "rrt_mppi")
FORCE = ("none_apf", "none_wall", "astar_virtual", "astar_apf", "rrt_apf")
METHODS = CROSS + FORCE + ("none_dwa",)
KINDS = ("random", "u_shape", "narrow")


def design(suite, first, count):
    if suite == "smoke":
        return [(s, 42000) for s in KINDS]
    if suite == "course":
        return [(s, n) for n in range(42000, 42010) for s in KINDS]
    if suite == "stress":
        return [(s, n) for n in range(65000, 65005) for s in STRESS]
    if suite == "forks":
        return [(s, n) for n in range(67000, 67005) for s in FORKS]
    return [(suite, n) for n in range(first, first+count)]


def manifest(args, maps):
    files = [*sorted((ROOT/"navlab").rglob("*.py")), Path(__file__),
             Path(__file__).with_name("frontier_scenes.py")]
    return dict(suite=args.suite, maps=maps, seeds=args.seeds, methods=args.methods,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                platform=platform.system(), processor=platform.processor(), python=platform.python_version(),
                threads={k: os.getenv(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                   "MKL_NUM_THREADS", "JAX_PLATFORMS"]},
                versions={k: metadata.version(k) for k in ["ir-sim", "numpy", "scipy", "shapely", "jax"]
                          if k != "jax" or any(m.endswith("_mppi") for m in args.methods)},
                range_m=args.range_m, policy=args.policy, dwa_horizon=args.dwa_horizon,
                dwa_path_weight=args.dwa_path_weight, apf_profile=args.apf_profile,
                sources={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in files})


def trial(scene, name, seed, root, radius, policy, horizon=3., weight=0., profile="base"):
    planner, local = name.split("_")
    parameters = Parameters(route_search=planner, local_control=local, range_m=radius,
                            policy=policy, dwa_horizon=horizon, dwa_path_weight=weight,
                            apf_profile=profile)
    row = run(scene, "lidar_cross", parameters, root, algorithm_seed=seed)
    with np.load(root/(row["trace_id"]+".npz")) as z:
        t = z["decision_ms"]
        dw = np.diff(z["applied"][:, 1], prepend=0.)/.1
        row.update(configuration=name, planner=planner, control=local, decisions=len(t),
                   p95_ms=float(np.percentile(t, 95)) if len(t) else "",
                   over100=int(sum(t > 100)), angular_rms=np.sqrt(np.mean(dw**2)) if len(dw) else "",
                   stopped_steps=int(sum(z["applied"][:, 0] < .01)),
                   first_terminal_s=next((float(i)/10 for i, x in zip(z["route_ticks"],
                                                                      z["route_terminal"]) if x), ""))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", choices=("smoke", "course", "stress", "forks", *KINDS, *STRESS),
                   default="course")
    p.add_argument("--first", type=int, default=42000)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(CROSS))
    p.add_argument("--seeds", nargs="+", type=int, default=[17])
    p.add_argument("--range-m", type=float, default=6.)
    p.add_argument("--dwa-horizon", type=float, default=3.)
    p.add_argument("--dwa-path-weight", type=float, default=0.)
    p.add_argument("--apf-profile", choices=("base", "slow"), default="base")
    p.add_argument("--policy", choices=("basic", "wide", "lookahead", "steady"), default="wide")
    args = p.parse_args()
    if args.count < 1 or any(len(x) != len(set(x)) for x in (args.seeds, args.methods)):
        p.error("Require distinct seeds, distinct methods and a positive count")
    logging.disable(logging.WARNING)
    maps = design(args.suite, args.first, args.count)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"design.json").write_text(json.dumps(manifest(args, maps), indent=2), encoding="utf8")
    rows = []
    total = len(maps)*len(args.seeds)*len(args.methods)
    for k, seed in enumerate(args.seeds):
        for i, (kind, index) in enumerate(maps):
            scene = fixture(kind, index)
            offset = (k+i) % len(args.methods)
            for name in args.methods[offset:]+args.methods[:offset]:
                row = trial(scene, name, seed, args.out/"traces", args.range_m, args.policy,
                            args.dwa_horizon, args.dwa_path_weight, args.apf_profile)
                rows.append(row)
                write_csv(rows, args.out/"episodes.csv")
                print(f"{len(rows)}/{total} {scene.name} {name} s{seed} {row['failure_reason'] or 'ok'} "
                      f"{row['sim_time_s']}s {row['min_clearance_m']:.3f}m "
                      f"{row['decision_mean_ms']:.1f}ms routes={row['routes']}", flush=True)


if __name__ == "__main__":
    main()
