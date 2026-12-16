"""Exploratory follow-up on the hardest ten maps. Reuse all seeds, not just failures."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np

from navlab.evaluation.p1_maps import gates
from navlab.evaluation.runner import run, write_csv
from navlab.methods.rrt_adaptive import Parameters
from .verify_p1 import check_episode, records


def tasks():
    for i in range(10):
        for seed in (11,12,13):
            for budget in ((200,500) if (i+seed)%2 else (500,200)):
                yield gates(i,.9,True),seed,budget


def follow_up(folder):
    folder.mkdir(exist_ok=False)
    rows = []
    with ZipFile(folder/"traces.zip","x") as archive:
        for scene,seed,budget in tasks():
            path = folder/"traces"/str(budget)
            row = run(scene,"rrt_adaptive",Parameters(max_iterations=budget),path,algorithm_seed=seed)
            file = path/(row["trace_id"]+".npz")
            key = file.relative_to(folder).as_posix()
            archive.write(file,key)
            rows.append(dict(budget=budget,trace_file=key,**row))
    write_csv(rows,folder/"episodes.csv")


def verify(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    rows = records(folder/"episodes.csv")
    with ZipFile(folder/"traces.zip") as archive:
        for (scene,seed,budget),r in zip(tasks(),rows,strict=True):
            key = f"traces/{budget}/{scene.name}__rrt_adaptive__s{seed}.npz"
            assert r["trace_file"]==key and int(r["budget"])==budget
            assert json.loads(r["parameters_json"])==Parameters(max_iterations=budget).dict()
            with np.load(BytesIO(archive.read(key))) as data:
                check_episode(r,scene,(),data)
    for budget in (200,500):
        group = [r for r in rows if int(r["budget"])==budget]
        print("Budget",budget,"successes",sum(int(r["success"]) for r in group),
              "collisions",sum(int(r["collision"]) for r in group),"episodes",len(group))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    folder = args.directory/"followup"
    if not args.verify_only:
        follow_up(folder)
    verify(folder)
