"""Matched path-cost and horizon experiments. Keep the earlier DWA runs intact."""
import csv
import hashlib
import importlib.metadata
import json
import platform
from dataclasses import asdict

from .planners import Parameters
from .runner import KINDS, run, write_csv
from .verification import check_dwa
from .worlds import DT, ROOT, astar, generate

FOLDER = ROOT / "results" / "dwa_sensitivity"
MODES = ("none", "end", "mean", "max")
HORIZONS = (.5, 1., 2., 3., 5.)
WEIGHT = .05


def schedule():
    for kind in ("random", "u_shape"):
        for i, seed in enumerate(range(2000, 2010)):
            k = i % len(MODES)
            for mode in MODES[k:] + MODES[:k]:
                yield "cost", kind, seed, "astar_dwa", mode, 3.
    for kind in KINDS:
        for i, seed in enumerate(range(3000, 3010)):
            k = i % len(HORIZONS)
            methods = ["dwa", "astar_dwa"] if kind == "u_shape" else ["dwa"]
            for j, t in enumerate(HORIZONS[k:] + HORIZONS[:k]):
                for method in (methods if (i+j) % 2 == 0 else methods[::-1]):
                    yield "horizon", kind, seed, method, "none", t
    for mode in MODES:
        yield "case", "random", 1009, "astar_dwa", mode, 3.


def parameters(mode, horizon):
    if mode == "none":
        return Parameters(horizon=horizon)
    return Parameters(horizon=horizon, path_weight=WEIGHT, path_cost_mode=mode)


def key(row):
    return (row["experiment"], row["scene"], int(row["seed"]), row["method"],
            row["mode"], float(row["horizon_s"]))


def study(folder=FOLDER):
    check_dwa()
    tasks = list(schedule())
    scenes = {pair: generate(*pair) for pair in dict.fromkeys(t[1:3] for t in tasks)}
    for scene in scenes.values():
        astar(scene)
    meta = {
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ("ir-sim", "numpy", "shapely")},
        "source_sha256": {
            name: hashlib.sha256((ROOT / "navlab" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("runner.py", "planners.py", "worlds.py", "sensitivity.py")
        },
        "dt": DT, "default_parameters": Parameters().dict(), "weight": WEIGHT,
        "tasks": tasks, "scenes": [asdict(scene) for scene in scenes.values()],
    }
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "manifest.json"
    destination = folder / "episodes.csv"
    frozen = json.dumps(meta, indent=2)
    if config.exists():
        if config.read_text(encoding="utf-8") != frozen:
            raise ValueError("Different protocol or source. Use a fresh output directory.")
    elif destination.exists() or (folder / "traces").exists():
        raise ValueError("Missing experiment manifest. Use a fresh output directory.")
    else:
        config.write_text(frozen, encoding="utf-8")
    rows = []
    if destination.exists():
        with destination.open(encoding="utf-8-sig", newline="") as file:
            rows = [r for r in csv.DictReader(file)
                    if (folder / "traces" / (r["trace_id"] + ".npz")).is_file()]
    done = {key(r) for r in rows}
    if len(done) != len(rows) or not done.issubset(tasks):
        raise ValueError("Unexpected or duplicate episodes")
    for task in tasks:
        if task in done:
            continue
        experiment, kind, seed, method, mode, horizon = task
        row = run(scenes[kind, seed], method, parameters(mode, horizon),
                  folder / "traces", scene_dir=folder / "scenes")
        row.update(experiment=experiment, mode=mode)
        rows.append(row)
        write_csv(rows, destination)
        status = row["failure_reason"] or "success"
        print(f"[{len(rows)}/{len(tasks)}] {row['trace_id']} {status} {row['sim_time_s']:.1f}s", flush=True)
