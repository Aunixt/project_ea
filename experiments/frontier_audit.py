"""Independent post-run checks of scans, issued guides, motion and ground-truth gaps."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from shapely.geometry import LineString, Point, box

from navlab.methods._lidar import StaticLidar
from navlab.methods.frontier_mppi.mapping import FREE, UNKNOWN, GridSpace, ScanMap


def require(condition, what):
    if not condition:
        raise ValueError(what)


def continuous_gap(states, rectangles):
    xy = states[:, :2]
    line = LineString(xy) if len(xy) > 1 else Point(xy[0])
    obstacles = [box(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in rectangles]
    obstacles.append(box(0., 0., 20., 20.).boundary)
    return min(line.distance(wall) for wall in obstacles) - .2


def check_routes(z, scene, config, replay):
    """Optionally replay every sensor read. Check each guide at its issue time."""
    require(not len(z["global_path"]), "unexpected global guide")
    seen, hit = z["first_seen"], z["first_hit"]
    grid = ScanMap(config["beams"], config["range_m"], config["cell"])
    states = z["states"]
    steps = len(z["decision_ms"])
    require(steps == len(z["map_ms"]) == len(z["search_ms"]), "timing length")
    require(np.all((seen >= -1) & (seen < steps)), "invalid observation time")
    require(np.all((hit == -1) | ((hit >= seen) & (seen >= 0) & (hit < steps))), "hit time")
    if replay:
        lidar = StaticLidar(scene["rectangles"], grid.beams, grid.range_m)
        for t, pose in enumerate(states[:steps]):
            grid.update(pose, lidar.points(pose), t)
        np.testing.assert_array_equal(grid.first_seen, seen)
        np.testing.assert_array_equal(grid.first_hit, hit)
    else:
        grid.first_seen, grid.first_hit = seen, hit
    ticks = z["route_ticks"]
    require(np.all(np.diff(ticks) > 0) and np.all((ticks >= 0) & (ticks < steps)), "route ticks")
    require(len(ticks) == len(z["route_terminal"]) == len(z["frontiers"]), "route count")
    edges = 0
    for tick, terminal, frontier in zip(ticks, z["route_terminal"], z["frontiers"]):
        grid.cells = grid.at(tick)
        safe = GridSpace(grid.distances(), grid.cell)
        path = z[f"route_{tick}"]
        np.testing.assert_allclose(path[0], states[tick, :2], atol=1e-8)
        if terminal:
            np.testing.assert_allclose(path[-1], scene["goal"][:2], atol=1e-8)
        else:
            cell = np.floor(frontier / grid.cell).astype(int)
            neighbors = cell + np.array([[0, 1], [1, 0], [-1, 0], [0, -1]])
            valid = np.all((neighbors >= 0) & (neighbors < len(grid.axis)), axis=1)
            require(grid.cells[tuple(cell)] == FREE and
                    np.any(grid.cells[tuple(neighbors[valid].T)] == UNKNOWN), "invalid frontier")
        for a, b in zip(path, path[1:]):
            require(safe.clear(a, b), f"guide enters unknown or blocked area at {tick}")
            edges += 1
    return len(ticks), edges


def archived_course():
    base = "f18e3dc655a9f3bcf7a28392bcd1d01ba80499f8:output/course_final/"

    def read(name):
        return subprocess.check_output(["git", "show", base + name])

    rows = csv.DictReader(io.StringIO(read("data/episodes.csv").decode("utf-8-sig")))
    blobs = {(r["scene"], r["seed"], r["algorithm_seed"]): f"raw/{r['job']}/{r['trace_id']}.npz"
             for r in rows if r["method"] == "exact_mppi" and r["scene"] in
             ("random", "u_shape", "narrow")}

    def compare(row, z):
        data = read(blobs[row["scene"], row["seed"], row["algorithm_seed"]])
        with np.load(io.BytesIO(data)) as old:
            for name in ["states", "global_path", "applied"]:
                np.testing.assert_array_equal(z[name], old[name])
    return compare


def check_motion(row, z, scene):
    states, applied = z["states"], z["applied"]
    n = int(row["steps"])
    require(len(states) == n+1 and len(applied) == n, "state/action count")
    require(abs(n*.1 - float(row["sim_time_s"])) < 1e-8, "simulation clock")
    np.testing.assert_allclose(states[0], scene["start"], atol=1e-8)
    np.testing.assert_allclose(z["actions"], applied, atol=1e-7)
    delta = np.diff(applied, axis=0, prepend=np.zeros((1, 2)))
    require(np.all(np.isfinite(states)) and np.all(applied[:, 0] >= -1e-7), "state or reverse")
    require(np.all(np.abs(applied) <= np.array([1., 1.5])+1e-7), "velocity")
    require(np.all(np.abs(delta) <= np.array([.15, .3])+1e-7), "acceleration")
    gap = continuous_gap(states, scene["rectangles"])
    # Runner checks 11 points per segment, up to 5 mm from the true minimizer.
    error = float(row["min_clearance_m"]) - gap
    require(-1e-7 <= error <= .005001, "sampled gap")
    distance = np.linalg.norm(states[-1, :2] - scene["goal"][:2])
    require(abs(distance - float(row["goal_distance_m"])) < 1e-7, "goal distance")
    if row["success"] == "1":
        require(gap > 0 and distance < .3 and float(row["global_planning_ms"]) <= 5000
                and np.all(z["decision_ms"] <= 1000), "invalid success")
    return gap


def audit(root, replay=True, course=False):
    design = json.loads((root/"design.json").read_text(encoding="utf8"))
    expected = {(s, str(m), str(k), p) for s, m in design["maps"]
                for k in design["seeds"] for p in design["policies"]}
    compare = archived_course() if course else None
    references, report = {}, []
    with (root/"episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        policy = r["policy"]
        key = r["scene"], r["seed"], r["algorithm_seed"], policy
        require(key in expected, f"duplicate or unexpected {key}")
        expected.remove(key)
        folder = root / policy
        scene = json.loads((folder/f"scenes/{key[0]}_{key[1]}.json").read_text(encoding="utf8"))
        params = json.loads(r["parameters_json"])
        local = params.get("controller", params)
        require(local["range_m"] == design["range_m"], "range mismatch")
        require(references.setdefault(key[:2], (scene, local)) == (scene, local), "unpaired")
        count = edges = 0
        matched = False
        with np.load(folder / (r["trace_id"]+".npz")) as trace:
            gap = check_motion(r, trace, scene)
            if policy != "known":
                require(params["policy"] == policy, "policy mismatch")
                count, edges = check_routes(trace, scene, params, replay)
            elif compare:
                compare(r, trace)
                matched = True
        report.append(dict(policy=policy, trace_id=r["trace_id"], continuous_gap_m=gap,
                           scans_replayed=int(r["decisions"]) if replay and policy != "known" else 0,
                           routes_checked=count, edges_checked=edges, course_matched=int(matched)))
    require(not expected, f"missing {len(expected)} trials")
    with (root/"audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(root, len(report), "episodes",
          {k: sum(r[k] for r in report) for k in list(report[0])[3:]},
          "min continuous gap", min(r["continuous_gap_m"] for r in report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--skip-scan-replay", action="store_true")
    cli.add_argument("--match-course", action="store_true", help="Course 6 m cohorts only")
    args = cli.parse_args()
    for folder in args.folders:
        audit(folder, not args.skip_scan_replay, args.match_course)
