"""Replay the course implementations on a preselected subset against the archived trajectories."""
import argparse
import csv
import io
from pathlib import Path
import subprocess

import numpy as np

from navlab.environment.worlds import generate
from navlab.evaluation.runner import run, write_csv

COURSE = "f18e3dc655a9f3bcf7a28392bcd1d01ba80499f8:output/course_final/"
METHODS = ("apf", "dwa", "apf_escape", "apf_virtual", "astar_dwa")


def read(name):
    return subprocess.check_output(["git", "show", COURSE + name])


def main(out, ids):
    out.mkdir(parents=True, exist_ok=False)
    data = csv.DictReader(io.StringIO(read("data/episodes.csv").decode("utf-8-sig")))
    cohort = [r for r in data if r["phase"] in ("core", "upgrade") and r["method"] in METHODS]
    write_csv(cohort, out/"reference.csv")
    rows = []
    for row in cohort:
        instance = int(row["seed"])
        if instance not in ids:
            continue
        scene = generate(row["scene"], instance)
        new = run(scene, row["method"], None, out/"traces", algorithm_seed=instance)
        blob = read(f"raw/{row['job']}/{row['trace_id']}.npz")
        with np.load(io.BytesIO(blob)) as old, np.load(out/"traces"/(new["trace_id"]+".npz")) as trace:
            equal = all(np.array_equal(old[k], trace[k]) for k in ("states", "applied", "global_path"))
        rows.append(dict(method=row["method"], scene=row["scene"], seed=instance,
                         archived_job=row["job"], trace_id=new["trace_id"], identical=int(equal),
                         success=new["success"], failure_reason=new["failure_reason"],
                         sim_time_s=new["sim_time_s"], reference_time_s=row["sim_time_s"]))
        write_csv(rows, out/"matched.csv")
        print(len(rows), scene.name, row["method"], equal, flush=True)
    if len(rows) != len(ids)*3*len(METHODS) or not all(r["identical"] for r in rows):
        raise ValueError("Course check failed; inspect matched.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+", default=[42000])
    options = p.parse_args()
    main(options.out, options.ids)
