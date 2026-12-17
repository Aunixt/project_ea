"""Paired DWA experiments, isolated from the original 100-episode benchmark."""
import csv
import hashlib
import importlib.metadata
import json
import platform
from dataclasses import asdict

from .planners import Parameters
from .runner import KINDS, SEEDS, run, write_csv
from .worlds import DT, ROOT, astar, generate

STUDY = ROOT / "results" / "dwa_study"
MAIN_WEIGHT = 0.05
GUIDED_WEIGHTS = {
    "u_shape": (0.0, MAIN_WEIGHT, 0.15, 0.4),
    "random": (0.0, MAIN_WEIGHT),
}


def schedule():
    for kind in KINDS:
        for index, seed in enumerate(SEEDS):
            variants = [("dwa", 0.0)]
            variants.extend(("astar_dwa", w) for w in GUIDED_WEIGHTS.get(kind, ()))
            # Rotate the execution order across seeds to distribute warm-up costs.
            offset = index % len(variants)
            for method, weight in variants[offset:] + variants[:offset]:
                yield kind, seed, method, weight


def study(folder=STUDY):
    tasks = list(schedule())
    scenes = {(kind, seed): generate(kind, seed) for kind in KINDS for seed in SEEDS}
    for scene in scenes.values():
        astar(scene)
    manifest = {
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ("ir-sim", "numpy", "shapely")},
        "source_sha256": {
            name: hashlib.sha256((ROOT / "navlab" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("runner.py", "planners.py", "worlds.py")
        },
        "dt": DT, "default_parameters": Parameters().dict(), "main_weight": MAIN_WEIGHT,
        "tasks": tasks, "scenes": [asdict(scene) for scene in scenes.values()],
    }
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "manifest.json"
    csv_path = folder / "episodes.csv"
    frozen = json.dumps(manifest, indent=2)
    if config.exists():
        if config.read_text(encoding="utf-8") != frozen:
            raise ValueError("Study configuration changed. Specify a fresh directory with --output.")
    else:
        if csv_path.exists():
            raise ValueError("Existing study lacks a manifest. Archive it before starting a new study.")
        config.write_text(frozen, encoding="utf-8")

    rows = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    rows = [row for row in rows if (folder / "traces" / (row["trace_id"] + ".npz")).is_file()]
    done = {(row["scene"], int(row["seed"]), row["method"], float(row["path_weight"])) for row in rows}
    for task in tasks:
        if task in done:
            continue
        kind, seed, method, weight = task
        row = run(scenes[kind, seed], method, Parameters(path_weight=weight),
                  folder / "traces", scene_dir=folder / "scenes")
        rows.append(row)
        write_csv(rows, csv_path)
        status = row["failure_reason"] or "success"
        print(f"[{len(rows)}/{len(tasks)}] {row['trace_id']} {status} {row['sim_time_s']:.1f}s", flush=True)


def report(folder=STUDY):
    from .dwa_report import build
    build(folder, list(schedule()), MAIN_WEIGHT)
