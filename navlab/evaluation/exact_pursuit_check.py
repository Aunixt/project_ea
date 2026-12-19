"""Exploratory speed-matched Pure Pursuit comparison on the archived routes."""
import argparse
from pathlib import Path

import numpy as np

from .exact_ablation import route_for
from .exact_report import compare, key, steering
from .neupan_smoke import evaluate
from .point_cloud_report import read_rows
from .runner import KINDS, SEEDS, write_csv
from ..environment.worlds import generate
from ..methods.rrt_connect import Parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    pp = {}
    for kind in KINDS:
        for seed in SEEDS:
            scene = generate(kind, seed)
            route = route_for(scene, args.archive / "traces")
            folder = args.output / "pp093"
            r, _, path = evaluate(scene, "rrt_connect", folder, Parameters(cruise_speed=.93),
                                  shared_route=route)
            np.testing.assert_array_equal(path, route.path)
            with np.load(folder / (r["trace_id"] + ".npz")) as data:
                steering(r, data["applied"])
            pp[key(r)] = r
    write_csv(list(pp.values()), folder / "episodes.csv")
    comparisons = []
    for run in ("cpu_paired", "gpu_paired"):
        if not (args.output / run / "episodes.csv").exists():
            continue
        rows = [r for r in read_rows(args.output / run / "episodes.csv")
                if r["config"] == "circle-512-15-paired"]
        assert len(rows) == len(pp)
        for row in rows:
            with np.load(args.output / run / "traces" / (row["trace_id"] + ".npz")) as data:
                steering(row, data["applied"])
        for kind in ("all", *KINDS):
            group = [r for r in rows if kind == "all" or r["scene"] == kind]
            comparisons.append(compare(run, rows[0]["config"], kind, group, "pursuit-0.93", pp))
    write_csv(comparisons, args.output / "speed_matched.csv")


if __name__ == "__main__":
    main()
