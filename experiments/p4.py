"""Frozen paired evaluation. Four disjoint shards, split by map, never by controller."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import json

import numpy as np

from navlab.environment.worlds import Scene, generate, DT
from navlab.environment.doorways import PausingObstacle
from navlab.observation import MovingObstacle
from navlab.evaluation.runner import run, write_csv
from navlab.methods import load_method
from .verify_p1 import check_episode, records


def case(index, followup=False):
    seed = (37600 if followup else 27400)+index
    kind = ("random", "u_shape", "narrow", "cross", "mixed")[index//20]
    if index < 60:
        return generate(kind, seed), ()
    rng = np.random.default_rng(seed)
    walls = []
    if kind == "cross":
        x = rng.uniform(6., 14.)
        speed = (-1)**index*rng.uniform(.28, .68)
        mover = MovingObstacle(0, (x, 10-speed*(x-1.6)+rng.uniform(-.6,.6)), (0., speed), .3)
    else:
        # Independent geometry, approach direction and velocity. Half the
        # blockages persist. Other dwell times straddle the P3 threshold.
        x = rng.uniform(8.8, 11.2)
        gap = rng.uniform(.55, .63)
        low, high = 10-gap, 10+gap
        bottom, top = 0., 20.
        if rng.random() < .5:
            bottom = rng.uniform(3.8, 7.)
        else:
            top = rng.uniform(13., 16.2)
        walls = np.array([[x,(bottom+low)/2,.8,low-bottom],
                          [x,(high+top)/2,.8,top-high]]).tolist()
        stop = round((x-4+rng.uniform(-.3,.3))/DT)
        restart = None if index%2 else stop+int(rng.integers(6,60))
        speed = float(rng.choice([-1.,1.])*rng.uniform(.32,.65))
        mover = PausingObstacle(0, (x-.8, 10-speed*stop*DT), (0., float(speed)), .37, stop, restart)
    return Scene(kind, seed, [2.,10.,0.], [18.,10.,0.], walls), (mover,)


def schedule(part, followup=False, *, archived=False):
    methods = ["rrt_online","rrt_cached"]
    if archived:  # Preserve the original shuffled order for saved P4 traces only.
        methods = ["rrt_online","rrt_cost"] + (["rrt_cached"] if followup else [])
    for i in range((80 if followup else 0)+part,100,4):
        scene, movers = case(i, followup)
        for seed in (47, 89):
            rng = np.random.default_rng(scene.seed*100+seed)
            for method in rng.permutation(methods).tolist():
                yield scene, movers, seed, method


def execute(root, part, resume=False, followup=False):
    folder = root/str(part)
    folder.mkdir(parents=True, exist_ok=resume)
    table = folder/"episodes.csv"
    rows = records(table) if resume and table.exists() else []
    for index, (scene, movers, seed, method) in enumerate(schedule(part, followup)):
        if index < len(rows):
            row = rows[index]
            name = f"{scene.name}__{method}__s{seed}"
            if (row["trace_id"] != name or not (folder/(name+".npz")).exists()
                    or json.loads(row["parameters_json"]) != load_method(method).Parameters().dict()):
                raise ValueError(f"Unexpected checkpoint at {index}")
            continue
        row = run(scene, method, None, folder, algorithm_seed=seed, movers=movers)
        rows.append(row)
        if len(rows)%10 == 0:
            print(part, len(rows), flush=True)
            write_csv(rows, folder/"episodes.csv")


def combine(root, destination):
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    with ZipFile(destination/"traces.zip","x") as archive:
        for part in range(4):
            group = records(root/str(part)/"episodes.csv")
            for row in group:
                name = row["trace_id"]+".npz"
                archive.write(root/str(part)/name, name)
            rows.extend(group)
    write_csv(rows, destination/"episodes.csv")


def verify(folder, followup=False):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    rows = records(folder/"episodes.csv")
    archived = any(r["method"]=="rrt_cost" for r in rows)
    tasks = (task for part in range(4) for task in schedule(part, followup, archived=archived))
    with ZipFile(folder/"traces.zip") as archive:
        assert len(set(archive.namelist())) == len(rows) == ((120 if archived else 80) if followup else 400)
        for (scene, movers, seed, method), row in zip(tasks, rows, strict=True):
            assert row["trace_id"] == f"{scene.name}__{method}__s{seed}"
            assert (row["scene"],int(row["seed"]),row["method"],int(row["algorithm_seed"])) == (
                scene.kind,scene.seed,method,seed)
            # The cached controller inherited the same parameter schema and defaults.
            schema = "rrt_cached" if method=="rrt_cost" else method
            assert json.loads(row["parameters_json"]) == load_method(schema).Parameters().dict()
            with np.load(BytesIO(archive.read(row["trace_id"]+".npz"))) as data:
                check_episode(row, scene, movers, data)
                if row["failure_reason"] != "planning_failure":
                    assert sum(data["replan_ok"]) == int(row["replan_successes"])
                    for t in data["replan_steps"][data["replan_ok"]]:
                        path = data[f"route_{t}"]
                        np.testing.assert_allclose(path[[0,-1]], [data["states"][t,:2],scene.goal[:2]])
                    if method in ("rrt_cost","rrt_cached"):
                        choices = data["cost_choices"]
                        assert np.isfinite(choices).all()
                        assert sum(choices[:,3]==0)==int(row["deferred_routes"])
    print("Verified",len(rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--part",type=int,choices=range(4))
    mode.add_argument("--pack-to",type=Path)
    parser.add_argument("--resume",action="store_true",help="Continue an interrupted shard")
    parser.add_argument("--followup",action="store_true",help="Fresh mixed maps for cache validation")
    args = parser.parse_args()
    if args.part is not None:
        execute(args.directory,args.part,args.resume,args.followup)
    elif args.pack_to:
        combine(args.directory,args.pack_to)
        verify(args.pack_to,args.followup)
    else:
        verify(args.directory,args.followup)
