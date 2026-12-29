"""Doorway edge checks plus optional isolated IR-SIM driving diagnostics."""
import argparse
import io
import json
import logging
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np

from navlab.methods._lidar import StaticLidar
from navlab.methods.frontier_mppi.mapping import ScanMap, GridSpace
from .frontier_report import save, table


def walls_at(center, width):
    left, right = center - width/2, center + width/2
    return [[left/2, 10., left, .8], [(right+20.)/2, 10., 20.-right, .8]]


def probe(width, offset, cell, start_y=8.):
    # The opening and the start/target shift together. This only changes
    # alignment to the fixed grid; the relative geometry stays identical.
    center = 10. + offset
    walls = walls_at(center, width)
    pose = np.array([center, start_y, np.pi/2])
    end = np.array([center, 11.2])
    scan = StaticLidar(walls, 240, 6.).points(pose)
    grid = ScanMap(cell=cell)
    grid.update(pose, scan, 0)
    distances = grid.distances()
    hard = GridSpace(distances, cell)
    regular = GridSpace(distances, cell, .22)
    return dict(gap_m=width, shift_m=offset, cell_m=cell,
                physical_gap_per_side_m=round(width/2-.2, 4),
                hard_clear=int(hard.clear(pose[:2], end)),
                preferred_clear=int(regular.clear(pose[:2], end)))


def drive(folder):
    """Extra widths are diagnostics beyond the course range. Retain failures."""
    from navlab.environment.worlds import Scene
    from navlab.evaluation.runner import run
    from navlab.methods.frontier_mppi import Parameters
    from .frontier_audit import check_motion, check_routes

    folder.mkdir(parents=True, exist_ok=False)
    logging.disable(logging.WARNING)
    records = []
    for seed, width in ((k, w) for k in (17, 31, 73) for w in (.7, .8, 1., 1.2)):
        x = 10.025
        scene = Scene("narrow", 69000+round(100*width), [x, 2., np.pi/2],
                      [x, 18., 0.], walls_at(x, width))
        for label, cell in [("known", None), ("grid10", .1), ("grid05", .05)]:
            params = Parameters(cell=cell) if cell else Parameters().local()
            method = "frontier_mppi" if cell else "exact_mppi"
            row = run(scene, method, params, folder/label, algorithm_seed=seed)
            cfg = json.loads(row["parameters_json"])
            snapshot = json.loads((folder/label/f"scenes/{scene.name}.json").read_text(encoding="utf8"))
            with np.load(folder/label/(row["trace_id"]+".npz")) as z:
                gap = check_motion(row, z, snapshot)
                if cell:
                    check_routes(z, snapshot, cfg, True)
                times = z["decision_ms"]
                row.update(gap_m=width, variant=label, continuous_gap_m=gap,
                           p95_ms=float(np.percentile(times, 95)) if len(times) else "",
                           over100=int(np.sum(times > 100)))
            records.append(row)
            save(records, folder/"driving.csv")
            print(seed, width, label, row["failure_reason"] or "reached", row["sim_time_s"],
                  row["goal_distance_m"], flush=True)


def main(destination):
    rows = []
    for cell in (.1, .05):
        for width in (.5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7):
            group = [probe(width, (i+.5)*.005, cell) for i in range(20)]
            rows.extend(group)
            print(cell, width, sum(r["hard_clear"] for r in group),
                  sum(r["preferred_clear"] for r in group))
    destination.parent.mkdir(parents=True, exist_ok=True)
    save(rows, destination)


def package(folder, destination):
    """Keep the out-of-range doorway diagnostics separate from the main cohorts."""
    with ZipFile(destination/"gate_traces.zip", "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(folder.rglob("*")):
            if file.suffix in (".npz", ".json", ".yaml", ".csv"):
                archive.write(file, file.relative_to(folder))
    (destination/"gate_driving.csv").write_bytes((folder/"driving.csv").read_bytes())


def verify(directory, deep=False):
    from .frontier_audit import require, check_motion, check_routes
    rows = table(directory/"gate_driving.csv")
    expected = {(w, s, v) for w in (.7, .8, 1., 1.2) for s in (17, 31, 73)
                for v in ("known", "grid10", "grid05")}
    with ZipFile(directory/"gate_traces.zip") as archive:
        require(archive.testzip() is None, "gate ZIP CRC")
        published = (directory/"gate_driving.csv").read_text(encoding="utf-8-sig")
        require(published.splitlines() == archive.read("driving.csv").decode("utf-8-sig").splitlines(),
                "gate CSV")
        for row in rows:
            label = row["variant"]
            expected.remove((float(row["gap_m"]), int(row["algorithm_seed"]), label))
            if deep:
                scene = json.loads(archive.read(f"{label}/scenes/narrow_{row['seed']}.json"))
                with np.load(io.BytesIO(archive.read(f"{label}/{row['trace_id']}.npz"))) as z:
                    gap = check_motion(row, z, scene)
                    require(abs(gap - float(row["continuous_gap_m"])) < 1.e-8, "gate gap")
                    if label != "known":
                        check_routes(z, scene, json.loads(row["parameters_json"]), True)
    require(not expected, "missing doorway trials")
    probes = table(directory/"gate_probe.csv")
    require(len(probes) == 520, "gate count")
    if deep:
        for row in probes:
            values = probe(*[float(row[k]) for k in ("gap_m", "shift_m", "cell_m")])
            for k in ("hard_clear", "preferred_clear"):
                require(int(row[k]) == values[k], "gate edge check")
    print("Verified", len(rows), "extra doorway trials and", len(probes), "edge tests")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--drive", type=Path, help="Also compare full runs at four centered doorways")
    args = cli.parse_args()
    main(args.destination)
    if args.drive:
        drive(args.drive)
        package(args.drive, args.destination.parent)
