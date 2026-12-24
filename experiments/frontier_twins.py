"""Check action equality up to the first distinguishing observation in matched worlds."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from navlab.methods._lidar import StaticLidar
from .frontier_report import table, save
from .frontier_scenes import FORKS


def first_difference(a, b):
    n = min(len(a), len(b))
    changes = np.flatnonzero(np.any(a[:n] != b[:n], axis=1))
    return int(changes[0]) if len(changes) else n


def compare(root, record, a, b):
    first, second = record[a], record[b]
    policy = first["policy"]
    folder = root/policy
    sensors = []
    for row in (first, second):
        scene = json.loads((folder/f"scenes/{row['scene']}_{row['seed']}.json").read_text(encoding="utf8"))
        sensors.append(StaticLidar(scene["rectangles"], 240, float(row["range_m"])))
    with (np.load(folder/(first["trace_id"]+".npz")) as za,
          np.load(folder/(second["trace_id"]+".npz")) as zb):
        actions_a, actions_b = za["actions"], zb["actions"]
        states_a, states_b = za["states"], zb["states"]
        n = min(len(actions_a), len(actions_b))
        command = first_difference(actions_a, actions_b)
        observe = n
        for t in range(n):
            # Evaluate both worlds at exactly the same pose on the first trace.
            x, y = (s.points(states_a[t]) for s in sensors)
            if not np.array_equal(x, y):
                observe = t
                break
        if policy != "known":
            if not observe or command < observe:
                raise ValueError(f"Premature action difference on {first['trace_id']} vs {b}")
            np.testing.assert_array_equal(states_a[:observe+1], states_b[:observe+1])
            ta = za["route_ticks"]
            tb = zb["route_ticks"]
            np.testing.assert_array_equal(ta[ta < observe], tb[tb < observe])
            for t in ta[ta < observe]:
                np.testing.assert_array_equal(za[f"route_{t}"], zb[f"route_{t}"])
        return dict(seed=first["seed"], algorithm_seed=first["algorithm_seed"], policy=policy,
                    first=a, second=b, common_horizon=n, common_scan_steps=observe,
                    first_different_scan_s=round(observe*.1, 1) if observe < n else "",
                    first_different_command_s=round(command*.1, 1) if command < n else "",
                    command_before_scan=int(command < observe))


def evaluate(root):
    groups = {}
    for row in table(root/"episodes.csv"):
        key = row["seed"], row["algorithm_seed"], row["policy"]
        groups.setdefault(key, {})[row["scene"]] = row
    rows = [compare(root, group, a, b) for group in groups.values()
            for a, b in combinations(FORKS, 2)]
    save(rows, root/"twins.csv")
    for policy in sorted({r["policy"] for r in rows}):
        subset = [r for r in rows if r["policy"] == policy]
        print(policy, len(subset), "comparisons, command differs before observation in",
              sum(r["command_before_scan"] for r in subset))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    evaluate(cli.parse_args().root)
