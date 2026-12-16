"""Run independent P1 experiments from the repository root. Never overwrite a run."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..environment.worlds import ROOT, generate
from ..environment.obstacles import DYNAMIC_KINDS, DYNAMIC_SEEDS, initial_obstacles
from ..methods.rrt_connect import Parameters as RRT
from ..methods.rrt_adaptive import Parameters as Adaptive
from ..methods.rrt_dwa import Parameters as Fusion
from ..methods import load_method
from .p1_maps import gates, moving_case
from .p1_sampling import sampling
from .runner import KINDS, run, write_csv

STATIC = {
    "original": ("rrt_connect", RRT()),
    "fast": ("rrt_adaptive", Adaptive(adaptive_sampling=False, adaptive_speed=False)),
    "speed": ("rrt_adaptive", Adaptive(adaptive_sampling=False)),
    "full": ("rrt_adaptive", Adaptive()),
    "fusion": ("rrt_dwa", Fusion()),
    "astar": ("astar_dwa", None),
    "local": ("dwa", None),
}
PASSAGE = {
    "uniform": ("rrt_connect", RRT(passage_bias=0., max_iterations=200)),
    "fixed15": ("rrt_connect", RRT(max_iterations=200)),
    "adaptive": ("rrt_adaptive", Adaptive(max_iterations=200,adaptive_speed=False,speed_limit=.8)),
}
MOVING = {
    "original": STATIC["original"], "fusion": STATIC["fusion"],
    "reactive": ("rrt_dwa", Fusion(motion="reactive")),
    "predict": ("rrt_predictive", None),
}


def blocks():
    for kind in KINDS:
        for seed in range(4000,4010):
            yield "static", generate(kind,seed), (), 17, STATIC
    for double in (False, True):
        for i in range(10):
            for rng in (11,12,13):
                yield "passage", gates(i,.90,double), (), rng, PASSAGE
    for kind in DYNAMIC_KINDS:
        for seed in DYNAMIC_SEEDS:
            yield "pilot", generate(kind,seed), initial_obstacles(kind,seed), 17, MOVING
        for i in range(10):
            scene, movers = moving_case(kind,i)
            yield "moving", scene, movers, 17, MOVING


def schedule():
    shuffle = np.random.default_rng(2712)
    for suite, scene, movers, seed, variants in blocks():
        for name in shuffle.permutation(list(variants)):
            method, params = variants[name]
            yield suite, scene, movers, seed, str(name), method, params or load_method(method).Parameters()


def sources():
    files = [ROOT/"run.py", *sorted((ROOT/"navlab").rglob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files}


def experiments(folder):
    tasks = list(schedule())
    manifest = dict(python=platform.python_version(), platform=platform.system(),
                    packages={p:importlib.metadata.version(p) for p in ("numpy","shapely","ir-sim")},
                    episodes=len(tasks), source_sha256_lf=sources(),
                    scenes={scene.name:dict(scene=asdict(scene),movers=[asdict(m) for m in movers])
                            for _, scene, movers, *_ in tasks})
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    rows = []
    for suite, scene, movers, seed, variant, method, params in tasks:
        path = folder/"traces"/suite/variant
        row = run(scene,method,params,path,algorithm_seed=seed,movers=movers)
        filename = path/(row["trace_id"]+".npz")
        rows.append(dict(suite=suite,variant=variant,trace_file=filename.relative_to(folder).as_posix(),
                         **row))
        if len(rows)%10 == 0 or len(rows)==len(tasks):
            write_csv(rows,folder/"episodes.csv")
            print(f"{suite} {len(rows)}/{len(tasks)}",flush=True)
    if manifest["source_sha256_lf"] != sources():
        raise RuntimeError("Sources changed during experiment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--episodes-only",action="store_true",help="Use a completed planning.csv")
    args = parser.parse_args()
    if args.episodes_only:
        if not (args.directory/"planning.csv").is_file() or (args.directory/"manifest.json").exists():
            parser.error("Need an existing planning.csv and no episode run")
    else:
        args.directory.mkdir(parents=True,exist_ok=False)
        sampling(args.directory)
    experiments(args.directory)


if __name__ == "__main__":
    main()
