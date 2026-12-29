"""Repeat one fixed cohort and all earlier 100 ms outlier episodes, serially."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .frontier_report import table, save
from .frontier_scenes import fixture
from .lidar_frontier import episode


def export_times(output):
    """Save the repeat timings without duplicating all validated trajectories."""
    steps = {}
    for i, row in enumerate(table(output/"latency.csv")):
        with np.load(output/row["run"]/row["policy"]/(row["trace_id"]+".npz")) as z:
            steps[f"trial_{i}"] = z["decision_ms"]
    np.savez_compressed(output/"serial_ms.npz", **steps)


def repeat(roots, output):
    selected = []
    for root in roots:
        for row in table(root/"episodes.csv"):
            fixed = (root.name == "lidar_original" and row["algorithm_seed"] == "17"
                     and row["policy"] in ("known", "wide"))
            if fixed or int(row["over100"]):
                selected.append((root, row, fixed))
    if not selected:
        raise ValueError("No eligible trials")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for root, old, fixed in selected:
        name = old["trace_id"]+".npz"
        policy = old["policy"]
        where = output/root.name/policy
        scene = fixture(old["scene"], int(old["seed"]))
        new = episode(scene, policy, int(old["algorithm_seed"]), where, float(old["range_m"]))
        if old["trace_id"] != new["trace_id"] or json.loads(old["parameters_json"]) != json.loads(
                new["parameters_json"]):
            raise ValueError(f"Changed conditions on {name}")
        with np.load(root/policy/name) as prev, np.load(where/name) as now:
            for key in ("states", "applied", "global_path"):
                np.testing.assert_array_equal(prev[key], now[key])
            peak = int(np.argmax(prev["decision_ms"]))
            original_search = float(prev["search_ms"][peak]) if "search_ms" in prev else 0.
            times = now["decision_ms"]
            records.append(dict(run=root.name, policy=policy, trace_id=old["trace_id"],
                                fixed=int(fixed), decisions=len(times),
                                original_max_ms=old["decision_max_ms"], original_over100=old["over100"],
                                original_peak_tick=peak, original_search_ms=original_search,
                                same_tick_serial_ms=float(times[peak]),
                                serial_mean_ms=float(times.mean()),
                                serial_p95_ms=float(np.percentile(times, 95)),
                                serial_max_ms=float(times.max()),
                                serial_over100=int((times > 100).sum())))
        save(records, output/"latency.csv")
        print(len(records), "/", len(selected), root.name, policy, name, flush=True)
    export_times(output)
    for policy in ["known", "wide"]:
        trials = [r for r in records if r["fixed"] and r["policy"] == policy]
        if trials:
            values = []
            for r in trials:
                with np.load(output/r["run"]/policy/(r["trace_id"]+".npz")) as z:
                    values.extend(z["decision_ms"])
            print(policy, "fixed cohort", len(values), "steps, mean", np.mean(values),
                  "p95", np.percentile(values, 95), "max", max(values))
    print("Overshoots on rerun", sum(r["serial_over100"] for r in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("roots", type=Path, nargs="+")
    args = cli.parse_args()
    logging.disable(logging.WARNING)
    repeat(args.roots, args.output)
