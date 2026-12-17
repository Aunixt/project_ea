"""Run paired RRT trials in a new directory, then verify every archived trace."""
import argparse
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from navlab.evaluation.p1_experiment import sources
from navlab.evaluation.runner import run, write_csv
from navlab.methods import PlanningFailure
from navlab.methods.rrt_connect.planner import rrt_connect, SearchStats
from .p2_cases import schedule
from .verify_p1 import check_episode, records


def replay_search(scene, params, seed, method):
    stats = SearchStats()
    try:
        path = rrt_connect(scene, params, seed, adaptive=method=="rrt_guided", guided=method=="rrt_guided",
                           stats=stats)
    except PlanningFailure:
        path = np.empty((0, 2))
    return path, asdict(stats)


def experiment(folder):
    folder.mkdir(parents=True, exist_ok=False)
    tasks = list(schedule())
    manifest = dict(source_sha256_lf=sources(), episodes=len(tasks))
    (folder/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    rows = []
    with TemporaryDirectory(dir=folder) as scratch, ZipFile(folder/"traces.zip", "x") as archive:
        for suite, scene, movers, seed, method, params in tasks:
            row = run(scene, method, params, scratch, algorithm_seed=seed, movers=movers)
            file = Path(scratch)/(row["trace_id"]+".npz")
            archive.write(file, file.name)
            # Collect counters on a separate deterministic replay outside the timed run.
            stats = {} if movers else replay_search(scene, params, seed, method)[1]
            rows.append(dict(suite=suite, **row, **stats))
            if len(rows)%10 == 0 or len(rows)==len(tasks):
                print(suite, len(rows), "/", len(tasks), flush=True)
                write_csv(rows, folder/"episodes.csv")
    if sources() != manifest["source_sha256_lf"]:
        raise RuntimeError("Source changed during the experiment")


def verify(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    assert sources() == manifest["source_sha256_lf"]
    rows = records(folder/"episodes.csv")
    paths = {}
    with ZipFile(folder/"traces.zip") as archive:
        assert len(rows)==manifest["episodes"]==len(archive.namelist())==len(set(archive.namelist()))
        for task, row in zip(schedule(), rows, strict=True):
            suite, scene, movers, seed, method, params = task
            assert (suite, method, scene.kind, scene.seed, seed) == (
                row["suite"], row["method"], row["scene"], int(row["seed"]), int(row["algorithm_seed"]))
            assert row["trace_id"] == f"{scene.name}__{method}__s{seed}"
            assert params.dict() == json.loads(row["parameters_json"])
            with np.load(BytesIO(archive.read(row["trace_id"]+".npz"))) as trace:
                path = check_episode(row, scene, movers, trace)
            if movers:
                np.testing.assert_array_equal(paths.setdefault(scene.name, path), path)
            else:
                replay, stats = replay_search(scene, params, seed, method)
                np.testing.assert_array_equal(path, replay)
                assert all(int(row[k])==v for k, v in stats.items())
    print("PASS", len(rows), "episodes")
    for suite, method in sorted({(r["suite"], r["method"]) for r in rows}):
        group = [r for r in rows if r["suite"]==suite and r["method"]==method]
        print(suite, method, sum(int(r["success"]) for r in group), "/", len(group),
              "collisions", sum(int(r["collision"]) for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        experiment(args.directory)
    verify(args.directory)
