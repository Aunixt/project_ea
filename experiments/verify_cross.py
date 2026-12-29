"""Check the cross experiment offline, with optional scan replay or HTML generation."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .cross_audit import audit, require
from .cross_report import ROOTS, report
from .frontier_report import table


def compare_tables(expected, actual, ignore=()):
    left, right = table(expected), table(actual)
    require(len(left) == len(right), expected.name+" row count")
    for i, (a, b) in enumerate(zip(left, right)):
        require(a.keys() == b.keys(), expected.name+" columns")
        for key in a:
            if key in ignore or a[key] == b[key]:
                continue
            try:
                close = abs(float(a[key])-float(b[key])) < 1.e-7
            except ValueError:
                close = False
            require(close, f"{expected.name} row {i} {key}")


def unpack(directory, work):
    """Require the published experiment names, digests and in-tree members."""
    manifest = (directory/"SHA256SUMS").read_text(encoding="utf8").splitlines()
    expected = ["raw/cross_"+key+".zip" for key in ROOTS]
    require([line.split("  ")[1] for line in manifest] == expected, "archive set")
    roots = []
    for line in manifest:
        checksum, name = line.split("  ")
        path = directory/name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, name)
        root = work/path.stem
        with ZipFile(path) as z:
            require(all((work/f).resolve().is_relative_to(root.resolve()) for f in z.namelist()),
                    "unsafe archive member")
            z.extractall(work)
        roots.append(root)
    return roots


def check_traces(root):
    saved = root/"audit.csv"
    backup = root/"saved.csv"
    saved.rename(backup)
    audit(root)
    compare_tables(backup, saved, ignore=("previous_match",))
    saved.write_bytes(backup.read_bytes())


def verify(directory, work, deep=False, replay=None, workers=1):
    roots = unpack(directory, work)
    sources = {}
    for root in roots:
        design = json.loads((root/"design.json").read_text(encoding="utf8"))
        require(sources.setdefault("files", design["sources"]) == design["sources"],
                "different planner or experiment code across batches")
        rows = table(root/"episodes.csv")
        for row in rows:
            cfg = json.loads(row["parameters_json"])
            for param in ("policy", "range_m", "dwa_horizon", "dwa_path_weight", "apf_profile"):
                require(cfg[param] == design[param], f"parameter mismatch: {param}")
    twins = table(directory/"twins.csv")
    require(len(twins) == 14 and len({r["same_steps"] for r in twins}) == 1
            and int(twins[0]["same_steps"]) >= 40, "counterfactual log")
    if deep:
        from .cross_snapshots import snapshots
        if workers == 1:
            for root in roots:
                check_traces(root)
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(check_traces, roots))
        snapshots(roots[0], work/"snapshots.csv")
        compare_tables(directory/"snapshots.csv", work/"snapshots.csv",
                       ignore=("rrt_ms", "astar_ms"))
    out = work/"checked"
    report(roots, out)
    for name in ("summary.csv", "episodes.csv", "pairs.csv", "maps.csv"):
        compare_tables(directory/name, out/name)
    episodes = table(out/"episodes.csv")
    require(len(episodes) == 1010 and len({(r["scene"], r["seed"]) for r in episodes}) == 55,
            "missing trials or maps")
    matched = table(directory/"matched.csv")
    require(len(matched) == 150 and all(r["identical"] == "1" for r in matched),
            "course regression log")
    actual = {r["trace_id"]: r for r in table(directory/"reference.csv")}
    require(len(actual) == 150, "course trial count")
    for r in matched:
        old = actual.pop(r["trace_id"])
        require(old["success"] == r["success"] and old["sim_time_s"] == r["sim_time_s"],
                "course score differs")
    if (directory/"latency.csv").exists():
        rows = table(directory/"latency.csv")
        by_id = {r["trace_id"]: r for r in table(out/"episodes.csv")}
        with np.load(directory/"serial_ms.npz") as z:
            require(len(z.files) == len(rows), "serial trials")
            for i, row in enumerate(rows):
                times = z[f"trial_{i}"]
                old = by_id[row["trace_id"]]
                require(int(old["decisions"]) == len(times), "repeat duration")
                require(old["trajectory_sha256"] == row["trajectory_sha256"], "repeat states")
                require(int(row["over100"]) == sum(times > 100), "serial latency count")
                for key, stat in [("p95_ms", np.percentile(times, 95)),
                                  ("max_ms", max(times)), ("mean_ms", times.mean())]:
                    require(abs(float(row[key])-stat) < 1.e-7, key)
    if replay:
        from .cross_replay import render
        render(roots, replay)
    print("Verified all archives and aggregate tables.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("results/cross_20261225"))
    p.add_argument("--deep", action="store_true", help="Regenerate scans, verify routes and frozen grids")
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9),
                   help="Parallel archive checks during --deep")
    p.add_argument("--replay", type=Path, help="Destination for a self-contained offline HTML")
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        verify(args.directory, Path(tmp), args.deep, args.replay, args.workers)
