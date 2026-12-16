"""Blocked RRT planning experiment. Time ends before independent path validation."""
import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from shapely.geometry import LineString, box

from ..methods import PlanningFailure
from ..methods.rrt_connect.parameters import RRTParameters
from ..methods.rrt_connect.planner import SearchStats, rrt_connect
from .p1_maps import gates

BIASES = {"uniform": 0., "fixed05": .05, "fixed15": .15, "fixed30": .3,
          "fixed50": .5, "paired15": .15, "adaptive": .15}
BUDGETS = (100, 200, 500, 1000)
WIDTHS = (0.9, 1.0, 1.2)


def check_path(scene, path, margin):
    np.testing.assert_allclose(path[[0,-1]], [scene.start[:2],scene.goal[:2]])
    line = LineString(path)
    gaps = [line.distance(box(x-w/2, y-h/2, x+w/2, y+h/2))
            for x, y, w, h in scene.rectangles]
    gap = min(*gaps, float(np.min(np.minimum(path,20-path)))) - .2
    if gap < margin-1e-9:
        raise AssertionError(f"Unsafe planned route in {scene.name}")
    return line.length, gap


def sampling(folder):
    rng = np.random.default_rng(1217)
    with (Path(folder)/"planning.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for width in WIDTHS:
            for budget in BUDGETS:
                for index in range(10):
                    scene = gates(index, width)
                    for seed in range(5):
                        for variant in rng.permutation(list(BIASES)):
                            p = RRTParameters(max_iterations=budget, passage_bias=BIASES[variant])
                            stats = SearchStats()
                            start = perf_counter()
                            try:
                                path = rrt_connect(scene, p, seed, stats=stats,
                                                   adaptive=variant in ("paired15","adaptive"),
                                                   feedback=variant=="adaptive")
                            except PlanningFailure:
                                path = None
                            ms = 1000*(perf_counter()-start)
                            length, gap = ("", "") if path is None else check_path(scene,path,p.path_margin)
                            row = dict(scene=scene.name,width_m=width,budget=budget,seed=seed,
                                       variant=variant,success=int(path is not None),ms=ms,
                                       length_m=length,clearance_m=gap,**asdict(stats))
                            if writer is None:
                                writer = csv.DictWriter(f,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                f.flush()
                print("Verified",width,budget,flush=True)


if __name__ == "__main__":
    import sys
    sampling(sys.argv[1])
