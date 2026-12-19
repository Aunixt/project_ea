"""Validate paired traces and summarize CPU/GPU EXACT-MPPI experiments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .point_cloud_report import read_rows
from .runner import write_csv, KINDS, SEEDS
from ..environment.swept_disc import SweptDisc
from ..environment.worlds import DT, generate


def steering(row, applied):
    changes = np.diff(applied[:, 1], prepend=0.)
    row["turn_variation"] = float(np.abs(changes).sum())
    if changes.size:
        row["rms_angular_accel"] = float(np.sqrt(np.mean((changes / DT)**2)))


def key(r):
    return r["scene"], int(r["seed"])


def check_trace(folder, row, archive):
    name = f"{row['scene']}_{row['seed']}"
    with np.load(folder / "traces" / (row["trace_id"] + ".npz")) as trace:
        state, applied, times = trace["states"], trace["applied"], trace["decision_ms"]
        steering(row, applied)
        reference = archive / "traces" / name / "main"
        with np.load(reference / f"{name}__rrt_connect__s17.npz") as prior:
            np.testing.assert_array_equal(trace["global_path"], prior["global_path"])
        assert int(row["steps"]) == len(state) - 1 == len(applied)
        previous = np.vstack([np.zeros(2), applied])[:-1]
        for velocity in [trace["actions"], applied]:
            assert np.all(velocity >= [-1e-8, -1.50000001])
            assert np.all(velocity <= [1.00000001, 1.50000001])
            assert np.all(np.abs(velocity - previous) <= [0.15000001, 0.30000001])
        scene = generate(*key(row))
        clear = SweptDisc(scene.rectangles, 0.).clear
        if int(row["success"]):
            assert np.linalg.norm(state[-1, :2] - scene.goal[:2]) < .3
            assert all(clear(a, b) for a, b in zip(state[:-1, :2], state[1:, :2]))
        return times


def summarize(label, config, kind, rows, times):
    ok = [r for r in rows if int(r["success"])]
    latency = np.concatenate([times[key(r)] for r in rows])
    stats = dict(run=label, config=config, scene=kind, episodes=len(rows), successes=len(ok),
                 collisions=sum(int(r["collision"]) for r in rows), steps=len(latency),
                 mean_ms=latency.mean(), p95_ms=np.percentile(latency, 95),
                 max_ms=latency.max(), over100=int((latency > 100).sum()),
                 median_setup_ms=np.median([float(r["backend_setup_ms"]) for r in rows]))
    for field in ("sim_time_s", "path_length_m", "min_clearance_m", "turn_variation", "rms_angular_accel"):
        stats["mean_" + field] = np.mean([float(r[field]) for r in ok]) if ok else ""
    return stats


def compare(label, config, kind, rows, name, refs):
    pairs = [(r, refs[key(r)]) for r in rows if key(r) in refs]
    both = [(r, b) for r, b in pairs if int(r["success"]) and int(b["success"])]
    stats = dict(run=label, config=config, scene=kind, baseline=name,
                 matched=len(pairs), both_success=len(both))
    for field in ("sim_time_s", "path_length_m", "min_clearance_m", "turn_variation", "rms_angular_accel"):
        if not both or field not in both[0][1]:
            continue
        d = np.array([float(r[field]) - float(b[field]) for r, b in both])
        stats["median_delta_" + field] = np.median(d)
        stats["lower_" + field] = int((d < -1e-8).sum())
        stats["higher_" + field] = int((d > 1e-8).sum())
        if field == "sim_time_s":
            stats.update(faster=int((d < -1e-8).sum()), slower=int((d > 1e-8).sum()),
                         tied=int((np.abs(d) <= 1e-8).sum()))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    pursuit = {key(r): r for r in read_rows(args.archive / "pursuit_cruise_1ms.csv")}
    for (kind, seed), row in pursuit.items():
        path = args.archive / "pursuit_speed_check" / f"{kind}_{seed}" / (row["trace_id"] + ".npz")
        with np.load(path) as data:
            steering(row, data["applied"])
    original = {key(r): r for r in read_rows(args.archive / "episodes.csv")
                if r["study"] == "main" and r["method"] == "exact_mppi"}
    assert set(pursuit) == set(original) == {(k, s) for k in KINDS for s in SEEDS}
    summary, deltas, matched, details = [], [], [], []
    for folder in args.runs:
        meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
        assert meta["archived"] and meta["algorithm_seed"] == 17
        groups = defaultdict(dict)
        for row in read_rows(folder / "episodes.csv"):
            assert row["device"] == meta["platform"]
            group = groups[row["config"]]
            assert key(row) not in group
            group[key(row)] = row
        assert set(groups) == set(meta["configs"])
        for config, group in groups.items():
            assert set(group) == {(k, s) for k in KINDS for s in meta["seeds"]}
            times = {k: check_trace(folder, r, args.archive) for k, r in group.items()}
            subset = [r for r in group.values() if int(r["seed"]) == 1000]
            if subset:
                matched.append(summarize(folder.name, config, "seed1000", subset, times))
            for k, r in group.items():
                p = pursuit[k]
                record = dict(run=folder.name, config=config, scene=k[0], seed=k[1],
                              success=int(r["success"]), pp_success=int(p["success"]))
                for metric in ("sim_time_s", "path_length_m", "min_clearance_m", "turn_variation",
                               "rms_angular_accel"):
                    record[metric] = float(r[metric]) if metric in r else ""
                    record["pp_" + metric] = float(p[metric])
                details.append(record)
            references = {"pursuit-1.0": pursuit, "previous-polygon-cpu": original, **groups}
            for kind in ["all", *KINDS]:
                rows = [r for r in group.values() if kind == "all" or r["scene"] == kind]
                summary.append(summarize(folder.name, config, kind, rows, times))
                for name, refs in references.items():
                    if name != config:
                        deltas.append(compare(folder.name, config, kind, rows, name, refs))
    write_csv(summary, args.output / "summary.csv")
    write_csv(deltas, args.output / "paired.csv")
    write_csv(matched, args.output / "device_comparison.csv")
    write_csv(details, args.output / "vs_pursuit.csv")


if __name__ == "__main__":
    main()
