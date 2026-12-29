"""Replay both route solvers on identical observed grids, poses and targets.

This diagnostic conditions on a target having been selected by at least one
running system. It does not estimate an unconditional probability of reaching
the final goal. Timing excludes common mapping and frontier ranking.
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage

from navlab.methods import PlanningFailure
from navlab.methods.frontier_mppi.mapping import GridSpace, ScanMap
from navlab.methods.frontier_mppi.search import FrontierSearch
from navlab.methods.rrt_connect.planner import SearchStats
from navlab.methods.lidar_cross.astar import AStarSearch
from .frontier_report import save, table


def solve(solver, start, end, masks, samples):
    hard, regular, wide = masks

    def sample(rng):
        return samples[rng.integers(len(samples))]

    attempts = expanded = 0
    output = None
    begin = perf_counter()
    for space, preferred in ((regular, wide), (hard, regular)):
        if not space.contains(end):
            continue
        stats = SearchStats()
        attempts += 1
        try:
            output = solver.connect(start, end, space, preferred, stats, sample)
        except PlanningFailure:
            continue
        finally:
            expanded += stats.iterations
        while len(output) > 2 and space.clear(output[0], output[2]):
            output = np.delete(output, 1, axis=0)
        break
    elapsed = (perf_counter()-begin)*1000.
    result = dict(ms=elapsed, attempts=attempts, expanded=expanded, success=int(output is not None),
                  length_m="", bends="", relaxed="")
    if output is not None:
        if not all(hard.clear(a, b) for a, b in zip(output, output[1:])):
            raise ValueError("Invalid replayed edge")
        result.update(length_m=float(np.linalg.norm(np.diff(output, axis=0), axis=1).sum()),
                      bends=max(0, len(output)-2), relaxed=int(space is hard))
    return result


def snapshots(root, output):
    records = []
    seen = set()
    grid = ScanMap()
    for row in table(root/"episodes.csv"):
        with np.load(root/"traces"/(row["trace_id"]+".npz")) as z:
            grid.first_seen = z["first_seen"]
            grid.first_hit = z["first_hit"]
            for t, terminal in zip(z["route_ticks"], z["route_terminal"]):
                grid.cells = grid.at(t)
                start, end = z[f"route_{t}"][[0, -1]]
                key = sha256(grid.cells.tobytes()+start.tobytes()+end.tobytes()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                field = grid.distances()
                hard = GridSpace(field, grid.cell)
                si = tuple(np.floor(start/grid.cell).astype(int))
                margin = min(.22, field[si]-hard.threshold-1.e-6)
                masks = hard, GridSpace(field, grid.cell, margin), GridSpace(field, grid.cell, margin+.08)
                labels, _ = ndimage.label(hard.allowed)
                samples = (np.argwhere(labels == labels[si])+.5)*grid.cell
                result = dict(source=row["trace_id"], tick=int(t), scene=row["scene"],
                              seed=row["seed"], terminal=int(terminal), snapshot=key,
                              straight=int(hard.clear(start, end)), distance_m=math.dist(start, end))
                order = [("astar", AStarSearch), ("rrt", FrontierSearch)]
                if len(records) % 2:
                    order.reverse()
                for name, cls in order:
                    solver = cls(end, 17, 360, "wide")
                    stats = solve(solver, start, end, masks, samples)
                    result.update({name+"_"+k: v for k, v in stats.items()})
                records.append(result)
    save(records, output)
    for group in [records, [r for r in records if not r["straight"]]]:
        paired = [r for r in group if r["astar_success"] and r["rrt_success"]]
        print(len(group), "queries", len(paired), "paired")
        for method in ["astar", "rrt"]:
            ms = [x[method+"_ms"] for x in group]
            lengths = [x[method+"_length_m"] for x in paired]
            if ms:
                print(method, sum(x[method+"_success"] for x in group), "success, mean/p95 ms",
                      round(np.mean(ms), 3), round(np.percentile(ms, 95), 3),
                      "paired mean m", round(np.mean(lengths), 4) if lengths else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("course", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    snapshots(args.course, args.output)
